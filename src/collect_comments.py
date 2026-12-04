"""Collect comments from publicly accessible pages without login or bypasses."""
import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (compatible; PublicCommentResearch/1.0)"


def youtube_id(value):
    if re.fullmatch(r"[\w-]{11}", value.strip()):
        return value.strip()
    u = urlparse(value)
    if u.hostname in {"youtu.be", "www.youtu.be"}:
        return u.path.strip("/").split("/")[0]
    if u.hostname and u.hostname.endswith("youtube.com"):
        if u.path == "/watch":
            return parse_qs(u.query).get("v", [""])[0]
        m = re.match(r"/(?:shorts|embed)/([\w-]+)", u.path)
        if m:
            return m.group(1)
    raise ValueError("유효한 YouTube 영상 URL/ID가 아닙니다")


def walk_comments(obj):
    if isinstance(obj, dict):
        r = obj.get("commentRenderer")
        if r:
            c = r.get("contentText", {})
            text = "".join(x.get("text", "") for x in c.get("runs", [])) or c.get("simpleText", "")
            if text.strip():
                yield text.strip()
        entity = obj.get("commentEntityPayload")
        if entity:
            text = entity.get("properties", {}).get("content", {}).get("content", "")
            if text.strip():
                yield text.strip()
        for value in obj.values():
            yield from walk_comments(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_comments(value)


def find_dicts(obj, name):
    if isinstance(obj, dict):
        if name in obj:
            yield obj[name]
        for value in obj.values():
            yield from find_dicts(value, name)
    elif isinstance(obj, list):
        for value in obj:
            yield from find_dicts(value, name)


def continuation_token(item):
    renderer = item.get("continuationItemRenderer", {})
    return next((c["token"] for c in find_dicts(renderer, "continuationCommand") if c.get("token")), None)


def comment_section_token(initial):
    """First-page token of the comment section (not of related videos or chat)."""
    for section in find_dicts(initial, "itemSectionRenderer"):
        if section.get("sectionIdentifier") == "comment-item-section":
            for item in section.get("contents", []):
                token = continuation_token(item)
                if token:
                    return token
    return None


def next_page_token(page):
    """Token for the next page of top-level comments; reply and sort tokens are ignored."""
    for name in ("reloadContinuationItemsCommand", "appendContinuationItemsAction"):
        for action in find_dicts(page, name):
            for item in action.get("continuationItems", []):
                token = continuation_token(item)
                if token:
                    return token
    return None


def parse_initial(html):
    for pattern in (r"var ytInitialData\s*=\s*(\{.*?\})\s*;", r"ytInitialData\s*=\s*(\{.*?\})\s*;"):
        m = re.search(pattern, html, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    tag = BeautifulSoup(html, "html.parser").find("script", id="ytInitialData")
    if tag and tag.string:
        try:
            return json.loads(tag.string)
        except json.JSONDecodeError:
            pass
    return None


def youtube_comments(target, limit, delay):
    vid = youtube_id(target)
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9,en;q=0.5"})
    r = s.get(f"https://www.youtube.com/watch?v={vid}&hl=ko", timeout=30)
    r.raise_for_status()
    initial = parse_initial(r.text)
    if initial is None:
        raise RuntimeError("공개 영상 초기 데이터를 페이지에서 찾지 못했습니다")
    rows, seen = [], set()

    def add(obj):
        for text in walk_comments(obj):
            key = re.sub(r"\s+", " ", text).strip()
            if key not in seen:
                seen.add(key)
                rows.append({"text": text, "label": "", "source": f"youtube:{vid}"})
                if len(rows) >= limit:
                    break

    add(initial)
    key_m = re.search(r'"INNERTUBE_API_KEY":"([^"]+)"', r.text)
    ver_m = re.search(r'"INNERTUBE_CLIENT_VERSION":"([^"]+)"', r.text)
    if key_m and ver_m:
        token = comment_section_token(initial)
        endpoint = "https://www.youtube.com/youtubei/v1/next?key=" + key_m.group(1)
        headers = {"Content-Type": "application/json", "X-YouTube-Client-Name": "1", "X-YouTube-Client-Version": ver_m.group(1)}
        while token and len(rows) < limit:
            time.sleep(delay)
            body = {"context": {"client": {"clientName": "WEB", "clientVersion": ver_m.group(1), "hl": "ko", "gl": "KR"}}, "continuation": token}
            page = s.post(endpoint, json=body, headers=headers, timeout=30)
            if page.status_code in (403, 429):
                break
            page.raise_for_status()
            obj = page.json()
            add(obj)
            token = next_page_token(obj)
    now = datetime.now(timezone.utc).isoformat()
    for row in rows:
        row["collected_at"] = now
    return rows[:limit]


def dcinside_comments(url, limit, delay):
    gallery, post = dcinside_post_id(url)
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": url, "Accept-Language": "ko-KR,ko;q=0.9"})
    r = s.get(url, timeout=30)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    token = soup.select_one("input#e_s_n_o")
    gall_type = soup.select_one("input#_GALLTYPE_")
    if token is None or gall_type is None:
        raise RuntimeError("공개 게시글 페이지에서 댓글 요청 정보를 찾지 못했습니다")
    form = {"id": gallery, "no": post, "cmt_id": gallery, "cmt_no": post, "e_s_n_o": token.get("value", ""), "_GALLTYPE_": gall_type.get("value", ""), "sort": ""}
    rows, seen_ids, seen = [], set(), set()
    page = 1
    while len(rows) < limit:
        # The post page itself loads its comments with this request.
        time.sleep(delay)
        res = s.post("https://gall.dcinside.com/board/comment/", data={**form, "comment_page": page}, headers={"X-Requested-With": "XMLHttpRequest"}, timeout=30)
        if res.status_code in (403, 429):
            break
        res.raise_for_status()
        try:
            data = res.json()
        except ValueError:
            raise RuntimeError("DCInside 댓글 응답을 읽지 못했습니다 (차단 또는 형식 변경)")
        new_items = [c for c in data.get("comments") or [] if c.get("no") not in seen_ids]
        if not new_items:
            break
        for item in new_items:
            seen_ids.add(item.get("no"))
            # Skip ad bot entries and deleted comments; names and IPs are never stored.
            if item.get("nicktype") == "COMMENT_BOY" or str(item.get("is_delete", "0")) != "0" or item.get("del_yn") == "Y":
                continue
            text = BeautifulSoup(item.get("memo") or "", "html.parser").get_text(" ", strip=True)
            text = re.sub(r"\s+", " ", text).strip()
            if len(text) > 1 and text not in seen:
                seen.add(text)
                rows.append({"text": text, "label": "", "source": f"dcinside:{gallery}:{post}", "collected_at": datetime.now(timezone.utc).isoformat()})
                if len(rows) >= limit:
                    break
        page += 1
    return rows


def dcinside_post_id(url):
    q = parse_qs(urlparse(url).query)
    gallery, post = q.get("id", [""])[0], q.get("no", [""])[0]
    if not gallery or not post or not post.isdigit():
        raise ValueError("DCInside 게시글 전체 URL(id와 no 포함)을 입력하세요")
    return gallery, post


def main():
    p = argparse.ArgumentParser(description="공개 YouTube/DCInside 페이지 댓글 저장 (로그인·차단 우회 없음)")
    p.add_argument("--youtube", action="append", default=[], help="YouTube 공개 영상 URL/ID, 반복 가능")
    p.add_argument("--dcinside", action="append", default=[], help="DCInside 공개 게시글 전체 URL, 반복 가능")
    p.add_argument("--out", type=Path, default=Path("data/raw/claude_exports/comments_unlabeled.csv"))
    p.add_argument("--limit-per-target", type=int, default=200)
    p.add_argument("--delay", type=float, default=2.0)
    a = p.parse_args()
    if not a.youtube and not a.dcinside:
        p.error("--youtube 또는 --dcinside가 필요합니다")
    if not 1 <= a.limit_per_target <= 5000 or a.delay < 1:
        p.error("limit-per-target는 1~5000, delay는 1초 이상이어야 합니다")
    targets = [("youtube", x) for x in a.youtube] + [("dcinside", x) for x in a.dcinside]
    collected = []
    for i, (kind, target) in enumerate(targets):
        try:
            got = youtube_comments(target, a.limit_per_target, a.delay) if kind == "youtube" else dcinside_comments(target, a.limit_per_target, a.delay)
            print(f"{kind}: {len(got)} comments")
            collected.extend(got)
        except Exception as e:
            print(f"수집 실패 ({kind}): {e}", file=sys.stderr)
        if i + 1 < len(targets):
            time.sleep(a.delay)
    if not collected:
        sys.exit("공개 페이지에서 댓글을 수집하지 못했습니다. 접근 제한은 우회하지 않습니다.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["text", "label", "source", "collected_at"]
    with a.out.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if a.out.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(collected)
    print(f"Saved {len(collected)} unlabeled comments to {a.out}")


if __name__ == "__main__":
    main()
