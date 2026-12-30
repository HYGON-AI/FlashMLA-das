"""Resolve matching DTK wheels once for both build and test."""
import sys
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from packaging.tags import sys_tags
from packaging.utils import InvalidWheelFilename, parse_wheel_filename


class Wheels(HTMLParser):
    def __init__(self, package, prefix, tags):
        super().__init__()
        self.package = package
        self.prefix = prefix
        self.tags = tags
        self.versions = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag != "a" or "data-yanked" in attrs:
            return
        filename = unquote(urlsplit(attrs.get("href", "")).path.split("/")[-1])
        try:
            name, version, _, tags = parse_wheel_filename(filename)
        except InvalidWheelFilename:
            return
        if name == self.package and str(version).startswith(self.prefix) and tags & self.tags:
            self.versions.append(version)


def resolve(index, torch, triton):
    tags = set(sys_tags())
    for package, prefix in [
        ("torch", f"{torch}+dtk2610."),
        ("triton", f"{triton}+dtk2610.torch{torch.replace('.', '')}."),
    ]:
        wheels = Wheels(package, prefix, tags)
        with urlopen(f"{index}/{package}/", timeout=60) as page:
            wheels.feed(page.read().decode())
        if not wheels.versions:
            raise SystemExit(f"No compatible {package} {prefix} wheel")
        print(f"{package}=={max(wheels.versions)}")


if __name__ == "__main__":
    resolve(*sys.argv[1:])
