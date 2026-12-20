#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KidBox 开箱即用测试应用 hello-py。

行为：
1. 启动后立即向 stdout 打印欢迎语；
2. 每秒打印一条 tick 日志（用于验证 boxctl push 的实时日志链路）；
3. 跑完 TICKS 秒后向 stderr 输出错误并 sys.exit(3)，
   用于验证电视棒端“程序休息啦（退出码 3）”崩溃弹窗与 tail_logs。

想让它一直运行不退出：把 TICKS 改成 0（或任意负数）即可。
"""

import sys
import time

TICKS = 5
INTERVAL = 1.0


def main() -> None:
    print("你好，KidBox！hello-py 已启动", flush=True)
    print(
        "提示：每秒输出一条 tick，结束后会模拟一次小崩溃来展示崩溃弹窗",
        flush=True,
    )
    if TICKS > 0:
        for i in range(1, TICKS + 1):
            print(f"[tick {i}/{TICKS}] 拼图块已就位，小画家正在思考…", flush=True)
            time.sleep(INTERVAL)
        print(
            "哎呀，画笔没墨水啦！（退出测试：退出码 3）",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(3)

    # TICKS <= 0：持续运行，直到 boxctl stop / 手柄 Select+Start / 硬件热键停止
    n = 0
    while True:
        n += 1
        print(f"[tick {n}] 持续运行中…", flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
