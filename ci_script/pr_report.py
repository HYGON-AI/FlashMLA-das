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


def publish(pr, body, verdict, ok, url):
    current = json.loads(api(f"pulls/{pr['number']}"))
    if current["state"] != "open" or current["head"]["sha"] != pr["head"]["sha"]:
        return
    update_comment(pr["number"], body)
    api("check-runs", "-f", "name=FlashMLA HCU / JUnit", "-f", f"head_sha={pr['head']['sha']}",
        "-f", "status=completed", "-f", "conclusion=" + ("success" if ok else "failure"),
        "-f", f"details_url={url}", "-f", f"output[title]=FlashMLA HCU · {verdict}",
        "-f", f"output[summary]={body}")


def update_comment(number, body):
    path = f"issues/{number}/comments"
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
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr = event.get("pull_request")
    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        inputs = event["inputs"]
        pr = {"number": int(inputs["pr"]), "head": {"sha": inputs["sha"]}}
    run_id = os.environ["GITHUB_RUN_ID"]
    result = os.environ["RESULT"]
    sha = pr["head"]["sha"] if pr else os.environ["GITHUB_SHA"]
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
    revision = sha[:12]
    if os.environ.get("MERGE_SHA"):
        revision += " · merge " + os.environ["MERGE_SHA"][:12]
    body = "\n".join([MARKER, f"### FlashMLA HCU · {verdict}", f"[Actions run]({url}) · {revision} · {result}", "",
                      "| Torch / Triton | HCU | Passed scripts | Failed | Errors | Skipped | Reports |",
                      "|---|---|---:|---:|---:|---:|---|", *rows])
    print(body)
    print(f"::notice::FlashMLA HCU {verdict} — {url}")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(body, file=summary)
    if pr:
        publish(pr, body, verdict, ok, url)
    if not ok:
        sys.exit(1)
