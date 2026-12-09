"""Verify the local entry points for papers and reproduction reports."""

from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = (
    "README.md",
    "related_work/README.md",
    "related_work/papers/README.md",
    "related_work/papers/catalog.md",
    "related_work/notes/README.md",
    "related_work/resources/README.md",
    "related_work/surveys/README.md",
    "related_work/papers/kd-yolox-vit/README.md",
    "related_work/papers/rsfusiondet/README.md",
    "复现/README.md",
)
LINK = re.compile(r"\]\((?:<([^>]+)>|([^)\s]+))\)")


def local_links(document):
    content = document.read_text(encoding="utf-8-sig")
    for match in LINK.finditer(content):
        target = match.group(1) or match.group(2)
        if not target.startswith(("#", "http://", "https://", "mailto:")):
            yield (document.parent / unquote(target.split("#", 1)[0])).resolve()


def main():
    errors = []
    targets = {}
    for name in DOCUMENTS:
        document = ROOT / name
        targets[name] = list(local_links(document))
        errors.extend(
            f"{name}: missing {target}"
            for target in targets[name] if not target.exists()
        )

    catalog = ROOT / "related_work/papers"
    indexed_papers = {
        target if target.is_dir() else target.parent
        for target in targets["related_work/papers/catalog.md"]
    }
    for entry in sorted(catalog.iterdir()):
        if entry.is_dir() and entry.resolve() not in indexed_papers:
            errors.append(f"Paper missing from catalog: {entry.relative_to(ROOT)}")

    reports = ROOT / "复现/camera-baseline"
    indexed_reports = set(targets["复现/README.md"])
    report_pages = list(reports.glob("*.md")) + list(
        (reports / "annotation-issues").glob("*.md")
    )
    for report in sorted(report_pages):
        if report.resolve() not in indexed_reports:
            errors.append(f"Report missing from navigation: {report.relative_to(ROOT)}")

    for error in errors:
        print(error)
    print(f"{len(DOCUMENTS)} documents, {sum(map(len, targets.values()))} local links, "
          f"{len(report_pages)} report pages, {len(errors)} errors")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())

