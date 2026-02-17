"""
Agent 3: Build Knowledge Base Agent
Manages RFP and Proposal nodes in Neo4j with embedding-based similarity matching.
Two labels  : RFP, Proposal
Relationships: SIMILAR_TO (RFP<->RFP), MATCHED_TO (RFP->Proposal)
"""

import os
import json
import math
from neo4j import GraphDatabase
from openai import OpenAI, AsyncOpenAI

SIMILARITY_THRESHOLD = 0.70
EMBED_MODEL = "text-embedding-3-small"

KB_SYSTEM_PROMPT = """You are a Knowledge-Base Agent managing RFPs and Proposals in a Neo4j graph database.

Include exactly ONE command per reply when an action is needed:

1. ADD_RFP: {"id":"...", "sector":"...", "company":"...", "source":"...", "text":"..."}
   Store an RFP. "source" = where it came from.

2. ADD_PROPOSAL: {"id":"...", "sector":"...", "company":"...", "sent_to":"...", "text":"..."}
   Store a Proposal. "sent_to" = who it was sent to.

3. FIND_MATCHES: {"id":"..."}
   Find all similar RFPs and matched Proposals for a given RFP id.

4. SEARCH_KB: {"sector":"...", "company":"...", "text":"..."}
   Search by any combination of fields. All fields are optional.

5. LIST_ALL: {}
   List everything stored in the knowledge base.

Rules:
- Extract sector, company, source/sent_to, and text from the user's message.
- Generate a short unique id if the user doesn't provide one (e.g. RFP-001, PROP-001).
- If no command is needed, just respond conversationally.
- Always give a friendly, clear summary after the operation.
"""


class BuildKBAgent:
    """Knowledge-base agent backed by Neo4j Aura."""

    def __init__(self, api_key: str):
        self.async_llm = AsyncOpenAI(api_key=api_key)
        self.sync_llm = OpenAI(api_key=api_key)
        self.model = "gpt-4"

        uri = os.getenv("NEO4J_URI", "").replace("neo4j+s://", "neo4j+ssc://")
        self.driver = GraphDatabase.driver(
            uri,
            auth=(os.getenv("NEO4J_USERNAME", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
        )
        self.db = os.getenv("NEO4J_DATABASE", "neo4j")

    def close(self):
        self.driver.close()

    def verify_connection(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    # ----- embedding helpers -----

    def _embed(self, text: str) -> list[float]:
        r = self.sync_llm.embeddings.create(input=text, model=EMBED_MODEL)
        return r.data[0].embedding

    @staticmethod
    def _cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return dot / (na * nb) if na and nb else 0.0

    # ----- Neo4j CRUD -----

    def _add_rfp(self, d: dict) -> str:
        emb = self._embed(d["text"])
        with self.driver.session(database=self.db) as s:
            s.run(
                """MERGE (r:RFP {id: $id})
                   SET r.sector = $sector, r.company = $company,
                       r.source = $source, r.text = $text,
                       r.embedding = $emb, r.updatedAt = datetime()""",
                id=d["id"], sector=d["sector"], company=d["company"],
                source=d.get("source", ""), text=d["text"], emb=emb,
            )
            self._auto_link_rfp(s, d["id"], emb)
        return f"RFP **{d['id']}** stored ({d['sector']} / {d['company']}). Auto-linked to similar items."

    def _add_proposal(self, d: dict) -> str:
        emb = self._embed(d["text"])
        with self.driver.session(database=self.db) as s:
            s.run(
                """MERGE (p:Proposal {id: $id})
                   SET p.sector = $sector, p.company = $company,
                       p.sent_to = $sent_to, p.text = $text,
                       p.embedding = $emb, p.updatedAt = datetime()""",
                id=d["id"], sector=d["sector"], company=d["company"],
                sent_to=d.get("sent_to", ""), text=d["text"], emb=emb,
            )
            self._auto_link_proposal(s, d["id"], emb)
        return f"Proposal **{d['id']}** stored ({d['sector']} / {d['company']}). Auto-linked to matching RFPs."

    # ----- auto-linking helpers -----

    def _auto_link_rfp(self, s, rfp_id, emb):
        """Link new RFP -> similar RFPs (SIMILAR_TO) and -> matching Proposals (MATCHED_TO)."""
        for r in s.run("MATCH (r:RFP) WHERE r.id <> $id AND r.embedding IS NOT NULL "
                        "RETURN r.id AS id, r.embedding AS e", id=rfp_id):
            if self._cosine(emb, r["e"]) >= SIMILARITY_THRESHOLD:
                s.run("MATCH (a:RFP {id:$a}),(b:RFP {id:$b}) MERGE (a)-[:SIMILAR_TO]->(b)",
                      a=rfp_id, b=r["id"])

        for p in s.run("MATCH (p:Proposal) WHERE p.embedding IS NOT NULL "
                        "RETURN p.id AS id, p.embedding AS e"):
            if self._cosine(emb, p["e"]) >= SIMILARITY_THRESHOLD:
                s.run("MATCH (r:RFP {id:$r}),(p:Proposal {id:$p}) MERGE (r)-[:MATCHED_TO]->(p)",
                      r=rfp_id, p=p["id"])

    def _auto_link_proposal(self, s, prop_id, emb):
        """Link matching RFPs -> new Proposal (MATCHED_TO)."""
        for r in s.run("MATCH (r:RFP) WHERE r.embedding IS NOT NULL "
                        "RETURN r.id AS id, r.embedding AS e"):
            if self._cosine(emb, r["e"]) >= SIMILARITY_THRESHOLD:
                s.run("MATCH (r:RFP {id:$r}),(p:Proposal {id:$p}) MERGE (r)-[:MATCHED_TO]->(p)",
                      r=r["id"], p=prop_id)

    # ----- query helpers -----

    def _find_matches(self, d: dict) -> str:
        rid = d["id"]
        with self.driver.session(database=self.db) as s:
            rfp = s.run("MATCH (r:RFP {id:$id}) RETURN r.sector AS sector, r.company AS company",
                        id=rid).single()
            if not rfp:
                return f"RFP **{rid}** not found."

            lines = [f"**RFP {rid}** — {rfp['sector']} / {rfp['company']}\n"]

            sim = s.run(
                "MATCH (a:RFP {id:$id})-[:SIMILAR_TO]-(b:RFP) "
                "RETURN b.id AS id, b.sector AS sector, b.company AS company", id=rid
            ).data()
            if sim:
                lines.append("Similar RFPs:")
                for r in sim:
                    lines.append(f"  - {r['id']} ({r['sector']} / {r['company']})")

            props = s.run(
                "MATCH (a:RFP {id:$id})-[:MATCHED_TO]->(p:Proposal) "
                "RETURN p.id AS id, p.sector AS s, p.company AS c, p.sent_to AS st", id=rid
            ).data()

            props_via = s.run(
                "MATCH (a:RFP {id:$id})-[:SIMILAR_TO]-(b:RFP)-[:MATCHED_TO]->(p:Proposal) "
                "RETURN DISTINCT p.id AS id, p.sector AS s, p.company AS c, p.sent_to AS st", id=rid
            ).data()

            all_props = {p["id"]: p for p in props + props_via}
            if all_props:
                lines.append("Matched Proposals:")
                for p in all_props.values():
                    lines.append(f"  - {p['id']} ({p['s']} / {p['c']}, sent to: {p['st']})")

            seen = set(all_props.keys())
            sector_extra = s.run(
                "MATCH (p:Proposal) WHERE p.sector = $sec AND NOT p.id IN $skip "
                "RETURN p.id AS id, p.company AS c LIMIT 5",
                sec=rfp["sector"], skip=list(seen),
            ).data()
            if sector_extra:
                lines.append(f"Other {rfp['sector']} proposals:")
                for p in sector_extra:
                    lines.append(f"  - {p['id']} ({p['c']})")

            if len(lines) == 1:
                lines.append("No matches found yet.")
            return "\n".join(lines)

    def _search(self, d: dict) -> str:
        conds, params = [], {}
        if d.get("sector"):
            conds.append("toLower(n.sector) CONTAINS toLower($sector)")
            params["sector"] = d["sector"]
        if d.get("company"):
            conds.append("toLower(n.company) CONTAINS toLower($company)")
            params["company"] = d["company"]
        if d.get("text"):
            conds.append("toLower(n.text) CONTAINS toLower($text)")
            params["text"] = d["text"]
        where = " AND ".join(conds) if conds else "true"

        with self.driver.session(database=self.db) as s:
            rfps = s.run(
                f"MATCH (n:RFP) WHERE {where} RETURN n.id AS id, n.sector AS s, n.company AS c LIMIT 10",
                **params,
            ).data()
            props = s.run(
                f"MATCH (n:Proposal) WHERE {where} RETURN n.id AS id, n.sector AS s, n.company AS c LIMIT 10",
                **params,
            ).data()

        if not rfps and not props:
            return "No results found."
        lines = []
        if rfps:
            lines.append(f"RFPs ({len(rfps)}):")
            for r in rfps:
                lines.append(f"  - {r['id']} ({r['s']} / {r['c']})")
        if props:
            lines.append(f"Proposals ({len(props)}):")
            for p in props:
                lines.append(f"  - {p['id']} ({p['s']} / {p['c']})")
        return "\n".join(lines)

    def _list_all(self) -> str:
        with self.driver.session(database=self.db) as s:
            rfps = s.run("MATCH (r:RFP) RETURN r.id AS id, r.sector AS s, r.company AS c ORDER BY r.id").data()
            props = s.run("MATCH (p:Proposal) RETURN p.id AS id, p.sector AS s, p.company AS c ORDER BY p.id").data()
        if not rfps and not props:
            return "Knowledge base is empty."
        lines = []
        if rfps:
            lines.append(f"RFPs ({len(rfps)}):")
            for r in rfps:
                lines.append(f"  - {r['id']} ({r['s']} / {r['c']})")
        if props:
            lines.append(f"Proposals ({len(props)}):")
            for p in props:
                lines.append(f"  - {p['id']} ({p['s']} / {p['c']})")
        return "\n".join(lines)

    # ----- command dispatcher -----

    def _dispatch(self, text: str) -> str | None:
        commands = {
            "ADD_RFP:": self._add_rfp,
            "ADD_PROPOSAL:": self._add_proposal,
            "FIND_MATCHES:": self._find_matches,
            "SEARCH_KB:": self._search,
            "LIST_ALL:": lambda _: self._list_all(),
        }
        for prefix, handler in commands.items():
            if prefix in text:
                try:
                    raw = text[text.index(prefix) + len(prefix):]
                    depth, end = 0, 0
                    for i, c in enumerate(raw):
                        if c == "{":
                            depth += 1
                        elif c == "}":
                            depth -= 1
                            if depth == 0:
                                end = i + 1
                                break
                    return handler(json.loads(raw[:end]))
                except Exception as e:
                    return f"Command failed: {e}"
        return None

    # ----- main entry point -----

    async def run(self, conversation_history: list[dict]) -> dict:
        messages = [{"role": "system", "content": KB_SYSTEM_PROMPT}]
        messages.extend(conversation_history)

        resp = await self.async_llm.chat.completions.create(
            model=self.model, messages=messages, temperature=0.3, max_tokens=2000,
        )
        assistant_text = resp.choices[0].message.content

        result = self._dispatch(assistant_text)

        if result:
            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({
                "role": "user",
                "content": f"DB result:\n\n{result}\n\nSummarize this for the user.",
            })
            followup = await self.async_llm.chat.completions.create(
                model=self.model, messages=messages, temperature=0.3, max_tokens=1000,
            )
            return {"response": followup.choices[0].message.content}

        return {"response": assistant_text}
