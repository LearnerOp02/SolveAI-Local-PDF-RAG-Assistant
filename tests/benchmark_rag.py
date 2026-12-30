"""
End-to-end speed and quality benchmark for the chat pipeline.

Needs a running Ollama server and the indexed disk-management PDF, so it
is not part of the unit tests. It imports the project found in the current
directory, which lets the same script measure two checkouts:

    python tests/benchmark_rag.py --output after.json

Questions go through app.chat_with_documents(), so conversation history has
exactly the shape the UI produces. The database is copied first: the real
one is never opened.
"""

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

# (set, name, conversation, facts). Only the last turn is scored. Each fact
# is a list of accepted spellings. "REFUSE" means the documents hold no answer.
CASES = [
    ("dev", "simple", ["What is seek time?"],
     [["move", "moving", "movement"], ["cylinder", "track"]]),
    ("dev", "pros-cons",
     ["What are the advantages and disadvantages of FCFS disk scheduling?"],
     [["simple", "simplest"], ["starv"], ["seek time"],
      ["inefficient"]]),
    ("dev", "compare", ["What is C-SCAN and how does it differ from SCAN?"],
     [["without servicing", "without processing", "without serving",
       "does not service", "not servicing"],
      ["other end", "starting end", "beginning"]]),
    ("dev", "three-part",
     ["What is a head crash, why does it happen, and can it be repaired?"],
     [["contact"], ["cannot", "can't", "not be repaired"],
      ["replace"]]),
    ("dev", "numbers",
     ["What does SSTF stand for, and how many cylinders of head movement "
      "does it need compared with FCFS?"],
     [["shortest seek time first"], ["236"], ["640", "632"]]),
    ("dev", "follow-up",
     ["Explain the SSTF algorithm.", "What are its disadvantages?"],
     [["starv"]]),
    ("dev", "separate-topics",
     ["What is rotational delay, what is swap space, and what is RAID?"],
     [["rotat"], ["virtual memory", "main memory"], ["redundan"]]),
    ("dev", "legacy-record", ["What is Python?"],
     [["programming language"]]),
    ("dev", "off-topic", ["What is the capital of France?"], "REFUSE"),

    ("held-out", "simple", ["What is swap space?"],
     [["virtual memory"], ["main memory"]]),
    ("held-out", "numbers", ["At what speeds do common disk drives spin?"],
     [["5,400", "5400"], ["15,000", "15000"]]),
    ("held-out", "two-part",
     ["What is stable storage used for and how is it implemented?"],
     [["write-ahead", "write ahead"], ["replicat"],
      ["independent failure", "nonvolatile"]]),
    ("held-out", "separate-topics",
     ["Explain tertiary storage, what the LOOK algorithm does, and what "
      "low-level formatting is."],
     [["removable", "low cost"], ["last request", "reverse"],
      ["sectors"]]),
    ("held-out", "pros-cons",
     ["What are the advantages and disadvantages of the SCAN algorithm?"],
     [["starv"], ["long waiting", "longer waiting", "waiting time"],
      ["end of the disk"]]),
    ("held-out", "follow-up-examples",
     ["What is tertiary storage?", "Give some examples"],
     [["floppy"], ["cd-rom"]]),
    ("held-out", "topic-switch",
     ["What is RAID?", "What is the C-LOOK algorithm?",
      "How is it different from LOOK?"],
     [["without servicing", "without serving", "does not service",
       "not servicing", "without processing"]]),
    ("fresh", "simple", ["What does a host controller do?"],
     [["controller"], ["bus", "command"]]),
    ("fresh", "two-topics",
     ["What does ZFS add beyond RAID, and what are the average seek time "
      "and transfer time?"],
     [["checksum"], ["transfer a block", "transfer time"], ["seek"]]),
    ("fresh", "follow-up",
     ["What is the C-SCAN algorithm?", "What are its advantages?"],
     [["uniform"], ["response time"]]),
    ("fresh", "steps",
     ["How does the SCAN algorithm process requests, step by step?"],
     [["one end"], ["other end"], ["revers"]]),
    ("held-out", "missing-detail",
     ["How much does a RAID system cost in dollars?"], "REFUSE"),
]

# Harder cases: whole-document questions and topics that are easy to mix up.
BROAD = [["schedul"], ["raid"], ["swap"],
         ["magnetic", "platter", "secondary storage", "disk structure"],
         ["tertiary", "stable storage", "format", "boot"]]

CASES += [
    ("quality", "summary", ["Summarize the key points."], BROAD),
    ("quality", "main-concept",
     ["Explain the main concept in simple terms."],
     [["disk"], ["schedul"], ["storage"]]),
    ("quality", "techniques", ["What are the important techniques?"],
     [["schedul"], ["raid", "stripi", "mirror"], ["swap", "format"]]),
    ("quality", "sstf-only", ["What are the disadvantages of SSTF?"],
     [["overhead"], ["starv"]]),
    ("quality", "scan-only", ["What are the disadvantages of SCAN?"],
     [["waiting"], ["end of the disk"]]),
    ("quality", "fcfs-only", ["What are the disadvantages of FCFS?"],
     [["seek time"], ["inefficient"]]),
    ("quality", "sstf-follow-up",
     ["Explain the SSTF algorithm.", "What are its disadvantages?"],
     [["starv"]]),
    ("quality", "cost-follow-up", ["What is RAID?", "What about its cost?"],
     "REFUSE"),
]

# Statements that belong to a different topic than the one asked about.
WRONG = {
    "sstf-only": ["just visited", "end of the disk", "seek movements"],
    "sstf-follow-up": ["just visited", "end of the disk", "seek movements"],
    "scan-only": ["overhead of finding", "seek movements"],
    "fcfs-only": ["just visited", "overhead of finding", "starve"],
    "cost-follow-up": ["increase the", "more expensive", "initial cost",
                       "add to the cost", "higher cost"],
}

REFUSAL = re.compile(
    r"couldn't find|could not find|not (?:\w+ ){0,3}(?:provide|mention|"
    r"contain|specif|include|state|available|address|cover|found|give|"
    r"establish)|no (?:\w+ ){0,3}(?:information|evidence|mention|details)|"
    r"insufficient|lacks?\b",
    re.IGNORECASE,
)


def score_facts(answer, facts):
    if facts == "REFUSE":
        return 1.0 if REFUSAL.search(answer) else 0.0
    text = answer.lower()
    return sum(any(v in text for v in fact) for fact in facts) / len(facts)


def citation_coverage(answer, valid):
    """Share of the answer's sentences that carry a valid citation."""

    cited = total = 0
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*+>]|\d+[.)])\s+", "", line).strip()
        if (len(line.split()) < 4 or line.startswith(("#", "|"))
                or line.rstrip("*").endswith(":")
                or re.fullmatch(r"\*\*[^*]+\*\*", line)):
            continue
        line = re.sub(r"([.!?])\s*((?:\[C\d+[^\]]*\]\s*)+)",
                      r" \2\1 ", line)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z*\"(])", line):
            if len(sentence.split()) < 4 or REFUSAL.search(sentence):
                continue
            total += 1
            cited += bool(valid & set(re.findall(r"\bC\d+", sentence)))
    return cited / total if total else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write detailed results as JSON")
    parser.add_argument("--set", choices=["dev", "held-out", "fresh", "quality"])
    parser.add_argument("--case", action="append",
                        help="run only this case; may be repeated")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    source = Path(os.environ.get(
        "BENCHMARK_DB", ROOT / "database" / "chroma_db"))
    if not source.is_dir():
        raise SystemExit(f"No indexed database at {source}")

    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / "chroma_db"
        shutil.copytree(source, copy)
        os.environ["CHROMA_PATH"] = str(copy)
        run(args)


def run(args):
    import ollama
    import app

    calls = []
    results = []
    original_chat = ollama.chat
    original_answer = app.rag.answer

    def recorded_chat(*positional, **options):
        response = original_chat(*positional, **options)
        calls.append((response.get("prompt_eval_count") or 0,
                      response.get("eval_count") or 0))
        return response

    def recorded_answer(*positional, **options):
        results.append(original_answer(*positional, **options))
        return results[-1]

    ollama.chat = recorded_chat
    app.rag.answer = recorded_answer

    # Load both models so the first case does not pay for it.
    app.chat_with_documents("What is a disk platter?", [])

    rows = []
    for _ in range(args.repeat):
        for group, name, turns, facts in CASES:
            if args.set and group != args.set:
                continue
            if args.case and name not in args.case:
                continue
            history = []
            for turn in turns:
                calls.clear()
                results.clear()
                started = time.perf_counter()
                _, _, history = app.chat_with_documents(turn, history)
                seconds = time.perf_counter() - started

            result = results[-1] if results else {
                "answer": "", "citations": []}
            answer = result["answer"]
            valid = {c["citation_id"] for c in result["citations"]}
            rows.append({
                "set": group, "case": name, "question": turns[-1],
                "seconds": round(seconds, 2), "llm_calls": len(calls),
                "prompt_tokens": sum(c[0] for c in calls),
                "output_tokens": sum(c[1] for c in calls),
                "facts": score_facts(answer, facts),
                "expects_answer": facts != "REFUSE",
                "cited": bool(valid & set(
                    re.findall(r"C\d+", answer))),
                "coverage": round(citation_coverage(answer, valid), 2),
                "failed": not results, "answer": answer,
                "wrong": sum(phrase in answer.lower()
                             for phrase in WRONG.get(name, [])),
            })
            row = rows[-1]
            print(f"{group:9}{name:20}{row['seconds']:7.2f}s "
                  f"calls={row['llm_calls']} in={row['prompt_tokens']:5} "
                  f"out={row['output_tokens']:4} facts={row['facts']:.2f} "
                  f"cited={row['cited']} coverage={row['coverage']:.2f} "
                  f"wrong={row['wrong']}",
                  flush=True)

    for group in ("dev", "held-out", "fresh", "quality"):
        chosen = [r for r in rows if r["set"] == group]
        if not chosen:
            continue
        answerable = [r for r in chosen if r["expects_answer"]]
        times = [r["seconds"] for r in chosen]
        print(f"\n{group}: median {statistics.median(times):.2f}s, "
              f"mean {statistics.mean(times):.2f}s, max {max(times):.2f}s | "
              f"facts {statistics.mean(r['facts'] for r in chosen):.0%} | "
              f"cited {sum(r['cited'] for r in answerable)}"
              f"/{len(answerable)} | "
              f"sentences cited "
              f"{statistics.mean(r['coverage'] for r in answerable):.0%} | "
              f"wrong-topic statements "
              f"{sum(r['wrong'] for r in chosen)} | "
              f"failures {sum(r['failed'] for r in chosen)}")

    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
