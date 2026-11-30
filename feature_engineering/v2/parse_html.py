"""Inert HTML tokenization with half-open, Unicode source offsets."""

import re
from html import unescape
from html.parser import HTMLParser

HEADINGS = set("h1 h2 h3 h4 h5 h6".split())
REGIONS = set("section article main header footer aside nav".split())
BLOCKS = HEADINGS | REGIONS | set(
    "address blockquote dd details div dl dt figure figcaption form hgroup hr "
    "li ol p pre summary table tbody td th thead tr ul title body".split()
)
VOID = set("area base br col embed hr img input link meta param source track wbr".split())
SKIP = set("script style template noscript iframe svg".split())
AUTO_CLOSE = {
    "li": {"li"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"},
    "tr": {"tr"}, "td": {"td", "th"}, "th": {"td", "th"},
}
SCOPES = {
    "li": {"ul", "ol"}, "dt": {"dl"}, "dd": {"dl"},
    "tr": {"table"}, "td": {"tr", "table"}, "th": {"tr", "table"},
}


class BlockParser(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=False)
        self.length = len(html)
        self.source = html
        self.lines = [0] + [m.end() for m in re.finditer("\n", html)]
        self.stack = []
        self.characters = []
        self.spans = []
        self.blocks = []
        self.region_headings = {}
        self.feed(html)
        self.close()
        self.flush()

    def source_offset(self):
        line, column = self.getpos()
        return self.lines[line - 1] + column

    def flush(self):
        if not self.characters:
            return
        text = "".join(self.characters)
        start = len(text) - len(text.lstrip())
        spans = self.spans[start:len(text.rstrip())]
        self.characters.clear()
        self.spans.clear()
        if not spans:
            return
        path = [tag for tag, _ in self.stack]
        tag = next((name for name in reversed(path) if name in BLOCKS), "text")
        regions = [(name, pos) for name, pos in self.stack if name in REGIONS]
        region = regions[-1] if regions else ("document", -1)
        headings = self.region_headings.setdefault(region, {})
        if tag in HEADINGS:
            level = int(tag[1])
            for previous in list(headings):
                if previous >= level:
                    del headings[previous]
            headings[level] = (text.strip(), spans[0][0])
        # Prefer the most specific active heading, including enclosing regions.
        title, title_offset = None, None
        for scope in reversed([("document", -1)] + regions):
            active = self.region_headings.get(scope, {})
            if active:
                title, title_offset = active[max(active)]
                break
        self.blocks.append({
            "index": len(self.blocks), "text": text.strip(),
            "start": spans[0][0], "end": spans[-1][1],
            "tag": tag, "tag_path": path, "depth": len(path),
            "region_tag": region[0], "region_start": region[1],
            "section_title": title, "section_start": title_offset,
            "relative_position": spans[0][0] / max(1, self.length),
            "source_spans": spans,
            "table_start": next((pos for name, pos in reversed(self.stack) if name == "table"), None),
            "row_start": next((pos for name, pos in reversed(self.stack) if name == "tr"), None),
            "list_start": next((pos for name, pos in reversed(self.stack) if name == "dl"), None),
            "nav_start": next((pos for name, pos in reversed(self.stack) if name == "nav"), None),
        })

    def handle_starttag(self, tag, attrs):
        if tag in BLOCKS or tag in SKIP:
            self.flush()
        closing = AUTO_CLOSE.get(tag, set()).copy()
        if tag in BLOCKS:
            closing.add("p")
        if tag in HEADINGS:
            closing.update(HEADINGS)
        for i in range(len(self.stack) - 1, -1, -1):
            old_tag = self.stack[i][0]
            if old_tag in SCOPES.get(tag, set()):
                break
            if old_tag in closing:
                del self.stack[i:]
                break
        if tag == "br":
            pos = self.source_offset()
            self.append("\n", [(pos, pos + len(self.get_starttag_text()))])
        if tag not in VOID:
            self.stack.append((tag, self.source_offset()))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                if any(name in BLOCKS or name in SKIP for name, _ in self.stack[i:]):
                    self.flush()
                del self.stack[i:]
                return

    def append(self, text, spans):
        if not any(tag in SKIP for tag, _ in self.stack):
            self.characters.extend(text)
            self.spans.extend(spans)

    def handle_data(self, data):
        pos = self.source_offset()
        self.append(data, [(i, i + 1) for i in range(pos, pos + len(data))])

    def entity(self, raw):
        pos = self.source_offset()
        # HTMLParser also accepts references without a terminating semicolon.
        end = pos + len(raw)
        if self.source[end:end + 1] == ";":
            end += 1
        value = unescape(self.source[pos:end])
        self.append(value, [(pos, end)] * len(value))

    def handle_entityref(self, name):
        self.entity("&" + name)

    def handle_charref(self, name):
        self.entity("&#" + name)


def parse_html(html):
    return BlockParser(html).blocks
