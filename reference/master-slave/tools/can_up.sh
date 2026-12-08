#!/bin/bash
# can_up.sh —— 按 USB-CAN 适配器【序列号】拉起主/从臂 CAN, 起固定别名(不随 USB 口/插拔顺序变)。
#
#   bash tools/can_up.sh          拉起 MAP 表里的适配器
#   bash tools/can_up.sh --list   只列出当前适配器的序列号(不改任何东西, 不需要 sudo)
#
# 哪个适配器接主臂、哪个接从臂: 拔掉其中一根 USB 再 --list, 消失的那个序列号就是它。

set -u

# ===== 序列号 -> "别名 波特率" =====
# 主从要对调时, 把下面两行的序列号互换即可(2026-11-27 按用户要求对调过一次)。
declare -A MAP=(
  [004400235746570F20383839]="can_leader 1000000"     # 主臂
  [004400304148570C20343133]="can_follower 1000000"   # 从臂
)

serial_of(){ cat "$(dirname "$(readlink -f /sys/class/net/$1/device 2>/dev/null)")/serial" 2>/dev/null; }

if [ "${1:-}" = "--list" ]; then
  for iface in $(ls /sys/class/net/ | grep -E '^can'); do
    s=$(serial_of "$iface")
    echo "$iface  serial=$s  ->  ${MAP[$s]:-(不在 MAP 表)}"
  done
  exit 0
fi

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

if ! lsmod | grep -q '^gs_usb'; then
  $SUDO modprobe gs_usb || { echo "❌ 无法加载 gs_usb 驱动"; exit 1; }
fi

# 先把 MAP 里的适配器都改成临时名: 主从对调时目标别名正被另一个适配器占着, 直接改名会失败
k=0
for iface in $(ls /sys/class/net/ | grep -E '^can'); do
  s=$(serial_of "$iface")
  [ -n "${MAP[$s]:-}" ] || continue
  $SUDO ip link set "$iface" down 2>/dev/null || true
  $SUDO ip link set "$iface" name "cantmp$k" || { echo "❌ $iface 改名失败(sudo 密码?)"; exit 1; }
  k=$((k+1))
done

found=0
for iface in $(ls /sys/class/net/ | grep -E '^can'); do
  readlink -f "/sys/class/net/$iface/device" 2>/dev/null | grep -q usb || continue
  s=$(serial_of "$iface")
  entry="${MAP[$s]:-}"
  if [ -z "$entry" ]; then
    echo "⚠️  $iface (serial=$s) 不在 MAP 表, 跳过"
    continue
  fi
  name=${entry%% *}; bitrate=${entry##* }
  found=$((found+1))
  $SUDO ip link set "$iface" down 2>/dev/null || true
  $SUDO ip link set "$iface" type can bitrate "$bitrate"
  [ "$iface" != "$name" ] && $SUDO ip link set "$iface" name "$name"
  # 发送队列 10 -> 1000: USB 调度瞬时停顿会打满默认队列 -> ENOBUFS -> 关节指令帧被丢
  $SUDO ip link set "$name" txqueuelen 1000
  $SUDO ip link set "$name" up || { echo "❌ $iface 拉起失败(sudo 密码?)"; exit 1; }
  echo "✅ $name @ $bitrate  (serial=$s)"
done

echo ""
echo "已拉起 $found 个 USB-CAN:"
ip -br link show type can
[ "$found" -eq 2 ] || { echo "❌ 应为 2 个(主臂+从臂)"; exit 1; }
