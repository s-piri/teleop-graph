"""只读体检: 连两台臂, 打印固件版本和关节角。不使能、不切模式、不发任何运动指令。

  python tools/check_arms.py                     # 按 config.json 的通道
  python tools/check_arms.py can0 can1           # 指定通道

用来确认: CAN 通了没、固件版本、哪根线是主臂(手动掰一下看哪行数字在变。
注意: 臂未使能时固件可能不推关节反馈, 那样两行都会显示"无反馈", 属正常)。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arm import NeroArm  # noqa: E402


def main():
    if len(sys.argv) >= 3:
        channels = {"leader": sys.argv[1], "follower": sys.argv[2]}
    else:
        acfg = json.loads((ROOT / "config.json").read_text())["arm"]
        channels = {"leader": acfg["leader_channel"], "follower": acfg["follower_channel"]}
    arms = {role: NeroArm(ch, role) for role, ch in channels.items()}
    print("每秒打印一次, Ctrl-C 退出。")
    try:
        while True:
            time.sleep(1.0)
            for role, a in arms.items():
                r = a.read()
                if r is None:
                    print(f"  {role:<8} {a.channel:<13} 无反馈")
                else:
                    q, _, age = r
                    print(f"  {role:<8} {a.channel:<13} "
                          f"[{' '.join(f'{v:+.2f}' for v in q)}]  反馈龄 {age * 1000:.0f}ms")
            print()
    except KeyboardInterrupt:
        pass
    finally:
        for a in arms.values():
            a.close()


if __name__ == "__main__":
    main()
