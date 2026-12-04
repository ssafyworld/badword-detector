"""점수 API 부하 시험. 직접 운영하는 서버에만 사용한다.

동시 접속 고정:  python -m src.load_test --concurrency 20 --seconds 20
초당 요청 고정:  python -m src.load_test --rate 200 --seconds 20
"""
import argparse
import json
import multiprocessing as mp
import random
import threading
import time

import requests

WORDS = ["안녕", "같이", "게임", "하실", "분", "지금", "어디야", "빨리", "와", "수고했어", "한판", "더", "ㅋㅋㅋ", "아이템", "팔아요",
         "던전", "가자", "힐", "좀", "줘", "진짜", "잘한다", "뭐하냐", "시발점", "새끼", "강아지", "존나", "재밌다", "ㅅㅂ", "렉", "걸려"]


def message(rng):
    # 대부분 서로 다른 문장이라 캐시가 거의 맞지 않는 불리한 조건이다.
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(2, 12)))


def user(url, stop_at, interval, offset, seed, out):
    # 실행마다 다른 문장이 나가야 이전 실행의 캐시가 결과를 좋게 만들지 않는다.
    rng, session = random.Random(f"{time.time_ns()}-{seed}"), requests.Session()
    due = time.perf_counter() + offset
    while True:
        if interval:
            time.sleep(max(due - time.perf_counter(), 0))
            begin, due = due, due + interval  # 밀린 시간도 지연에 포함
        else:
            begin = time.perf_counter()
        if begin >= stop_at or time.perf_counter() >= stop_at:
            return
        try:
            r = session.post(url + "/v1/score", json={"text": message(rng)}, timeout=10)
            ok, cached = r.status_code == 200, r.ok and r.json()["cached"]
        except requests.RequestException:
            ok, cached = False, False
        out.append(((time.perf_counter() - begin) * 1000, ok, cached))


def worker(url, seconds, threads, interval, first, total, queue):
    out, stop_at = [], time.perf_counter() + seconds
    pool = [threading.Thread(target=user, args=(url, stop_at, interval, interval * (first + i) / total if interval else 0, first + i, out))
            for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    queue.put(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--concurrency", type=int, default=20, help="가상 사용자 수")
    p.add_argument("--rate", type=float, default=0, help="초당 목표 요청 수(0이면 응답을 받는 즉시 다음 요청)")
    p.add_argument("--seconds", type=float, default=20)
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args()
    users = 128 if a.rate else a.concurrency
    interval = users / a.rate if a.rate else 0
    procs = min(a.processes, users)
    queue, running, first = mp.Queue(), [], 0
    for i in range(procs):
        n = users // procs + (i < users % procs)
        proc = mp.Process(target=worker, args=(a.url, a.seconds, n, interval, first, users, queue))
        proc.start()
        running.append(proc)
        first += n
    rows = [row for _ in running for row in queue.get()]
    for proc in running:
        proc.join()
    ms = sorted(r[0] for r in rows)
    pct = lambda q: round(ms[min(int(len(ms) * q), len(ms) - 1)], 1)
    print(json.dumps({"concurrency": None if a.rate else a.concurrency, "target_rps": a.rate or None, "requests": len(rows),
                      "errors": sum(not r[1] for r in rows), "rps": round(len(rows) / a.seconds), "p50_ms": pct(0.5), "p95_ms": pct(0.95),
                      "p99_ms": pct(0.99), "max_ms": round(ms[-1], 1), "over_200ms_pct": round(100 * sum(m > 200 for m in ms) / len(ms), 2),
                      "cache_hit_pct": round(100 * sum(r[2] for r in rows) / len(rows), 1)}))


if __name__ == "__main__":
    main()
