"""Summarize JUnit artifacts without extracting or executing PR files."""
import io
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def api(path, *args):
    return subprocess.check_output(["gh", "api", f"repos/{repo}/{path}", *args])


def counts(blob):
    with ZipFile(io.BytesIO(blob)) as archive:
        if archive.getinfo("junit.xml").file_size > 2_000_000:
            raise ValueError("oversize XML")
        xml = archive.read("junit.xml").decode("utf-8")
        if "<!" in xml or "\0" in xml:
            raise ValueError("unexpected XML declaration")
        root = ET.fromstring(xml)
        if not any(name.endswith(".html") for name in archive.namelist()):
            raise ValueError("missing HTML")
    cases = root.findall("testcase")
    failed, errors, skipped = (sum(c.find(tag) is not None for c in cases)
                               for tag in ("failure", "error", "skipped"))
    return len(cases) - failed - errors - skipped, failed, errors, skipped


def comment(run, body):
    owner = run["head_repository"]["owner"]["login"]
    prs = json.loads(api("pulls", "-X", "GET", "-f", "base=sync/hcu-20261222",
                         "-f", f"head={owner}:{run['head_branch']}"))
    for pr in prs:
        if pr["head"]["sha"] != run["head_sha"] or pr["head"]["repo"]["id"] != run["head_repository"]["id"]:
            continue
        path = f"issues/{pr['number']}/comments"
        comments = json.loads(api(path, "--paginate", "--slurp"))
        for page in comments:
            for item in page:
                if item["user"]["login"] == "github-actions[bot]" and item["body"].startswith(MARKER):
                    api(f"issues/comments/{item['id']}", "-X", "PATCH", "-f", f"body={body}")
                    return
        api(path, "-f", f"body={body}")


MARKER = "<!-- flashmla-hcu -->"
if __name__ == "__main__":
    repo = os.environ["GITHUB_REPOSITORY"]
    run = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()).get("workflow_run")
    run_id = run["id"] if run else os.environ["GITHUB_RUN_ID"]
    if run:
        jobs = json.loads(api(f"actions/runs/{run_id}/jobs"))["jobs"]
        if not any(j["name"] == "report" and j["conclusion"] != "skipped" for j in jobs):
            sys.exit(0)
    result = run["conclusion"] if run else os.environ["RESULT"]
    url = f"https://github.com/{repo}/actions/runs/{run_id}"
    artifacts = json.loads(api(f"actions/runs/{run_id}/artifacts"))["artifacts"]
    rows = []
    ok = result == "success"
    for torch, triton in [("2.13.0", "3.7.0"), ("2.11.0", "3.6.0")]:
        for model in ("bw1100", "bw1000"):
            name = f"junit-{torch}-hygon-{model}-1card"
            item = next((a for a in artifacts if a["name"] == name and not a["expired"]), None)
            row = f"| {torch} / {triton} | {model.upper()} |"
            if not item:
                rows.append(row + " — | — | — | — | No XML produced |")
                ok = False
                continue
            aid = item["id"]
            link = f"[JUnit + HTML]({url}/artifacts/{aid})"
            try:
                if item["size_in_bytes"] > 64 * 1024**2:
                    raise ValueError("artifact too large")
                p, f, e, s = counts(api(f"actions/artifacts/{aid}/zip"))
                ok = ok and p > 0 and not (f or e)
                rows.append(row + f" {p} | {f} | {e} | {s} | {link} |")
            except (BadZipFile, KeyError, ValueError, ET.ParseError, subprocess.CalledProcessError):
                rows.append(row + f" — | — | — | — | Invalid or incomplete {link} |")
                ok = False
    verdict = "PASS" if ok else "FAILED / INCOMPLETE"
    body = "\n".join([MARKER, f"### FlashMLA HCU · {verdict}", f"[Actions run]({url}) · {result}", "",
                      "| Torch / Triton | HCU | Passed scripts | Failed | Errors | Skipped | Reports |",
                      "|---|---|---:|---:|---:|---:|---|", *rows])
    print(body)
    print(f"::notice::FlashMLA HCU {verdict} — {url}")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(body, file=summary)
    if run:
        comment(run, body)
    elif not ok:
        sys.exit(1)
