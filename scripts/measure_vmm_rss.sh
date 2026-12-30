#!/usr/bin/env bash
set -euo pipefail

json_mode=0
metrics_mode=0
api_key="${BARE_API_KEY:-}"
explicit_pids=()

print_usage() {
    cat <<'USAGE_EOF'
USAGE:
  measure_vmm_rss.sh [--pid <pid> ...] [--metrics] [--api-key <key>] [--json] [-h|--help]

FLAGS
  --pid <pid>   Only report this PID. Repeatable. Must be a positive
                integer. Default: auto-discover live `bare serve`
                processes.
  --metrics     Opt-in: scrape http://127.0.0.1:<port>/metrics for each
                process and report bare_vmm_* gauges. Without this flag
                no HTTP request is made.
  --api-key <key>
                Bearer token for /metrics. Default: $BARE_API_KEY.
                Empty means no Authorization header.
  --json        Emit a JSON snapshot instead of human-readable text.
  -h, --help    Print this help and exit 0.

EXIT CODES
  0  Success (including when no matching processes are found).
  2  Unknown argument, missing flag value, or invalid --pid value.
USAGE_EOF
}

fail_usage() {
    printf 'error: %s\n' "$1" >&2
    print_usage >&2
    exit 2
}

while (( $# > 0 )); do
    case "$1" in
        -h|--help)
            print_usage
            exit 0
            ;;
        --json)
            json_mode=1
            shift
            ;;
        --metrics)
            metrics_mode=1
            shift
            ;;
        --api-key)
            if (( $# < 2 )); then
                fail_usage "--api-key requires a value"
            fi
            api_key=$2
            shift 2
            ;;
        --api-key=*)
            api_key=${1#--api-key=}
            if [[ -z $api_key ]]; then
                fail_usage "--api-key requires a value"
            fi
            shift
            ;;
        --pid)
            if (( $# < 2 )); then
                fail_usage "--pid requires a value"
            fi
            if [[ ! $2 =~ ^[1-9][0-9]*$ ]]; then
                fail_usage "--pid must be a positive integer: $2"
            fi
            explicit_pids+=("$2")
            shift 2
            ;;
        *)
            fail_usage "unknown argument: $1"
            ;;
    esac
done

timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)

mem_total_kb=$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)
mem_available_kb=$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)
mem_total_bytes=$(( ${mem_total_kb:-0} * 1024 ))
mem_available_bytes=$(( ${mem_available_kb:-0} * 1024 ))

parse_port() {
    local cmd=$1 token next port=8080
    local -a words
    read -ra words <<< "$cmd"
    local i
    for (( i = 0; i < ${#words[@]}; i++ )); do
        token=${words[i]}
        if [[ $token == --port=* ]]; then
            port=${token#--port=}
        elif [[ $token == --port && $(( i + 1 )) -lt ${#words[@]} ]]; then
            port=${words[i + 1]}
        fi
    done
    if [[ ! $port =~ ^[0-9]+$ ]]; then
        port=8080
    fi
    printf '%s' "$port"
}

# Collect raw ps lines: pid, rss (KiB), vsz (KiB), args.
raw_lines=()
if (( ${#explicit_pids[@]} > 0 )); then
    for pid in "${explicit_pids[@]}"; do
        line=$(ps -p "$pid" -o pid=,rss=,vsz=,args= 2>/dev/null || true)
        if [[ -n $line ]]; then
            raw_lines+=("$line")
        fi
    done
else
    while IFS= read -r line; do
        raw_lines+=("$line")
    done < <(ps -eo pid=,rss=,vsz=,args= | awk '{
        n = split($4, parts, "/")
        if (parts[n] == "bare" && $5 == "serve") print $0
    }')
fi

# Encode one record per line, fields separated by unit separator (0x1f):
# pid, port, rss_kb, vsz_kb, vmm_status, reserved, committed, peak, denied, cmd
# vmm_status is 1 only when --metrics was requested and the scrape succeeded.
encoded_records=()
for line in "${raw_lines[@]}"; do
    read -r pid rss_kb vsz_kb cmd <<< "$line"
    [[ -n ${pid:-} && -n ${rss_kb:-} && -n ${vsz_kb:-} ]] || continue
    port=$(parse_port "${cmd:-}")

    vmm_status=0
    vmm_reserved=""
    vmm_committed=""
    vmm_peak=""
    vmm_denied=""
    if (( metrics_mode )); then
        curl_args=(-sf --max-time 2)
        if [[ -n $api_key ]]; then
            curl_args+=(-H "Authorization: Bearer ${api_key}")
        fi
        metrics_output=$(curl "${curl_args[@]}" "http://127.0.0.1:${port}/metrics" 2>/dev/null) || metrics_output=""
        if [[ -n $metrics_output ]]; then
            vmm_status=1
            vmm_reserved=$(awk '$1 == "bare_vmm_reserved_virtual_bytes" {print $2; exit}' <<< "$metrics_output")
            vmm_committed=$(awk '$1 == "bare_vmm_committed_physical_bytes" {print $2; exit}' <<< "$metrics_output")
            vmm_peak=$(awk '$1 == "bare_vmm_peak_committed_bytes" {print $2; exit}' <<< "$metrics_output")
            vmm_denied=$(awk '$1 == "bare_vmm_denied_total" {print $2; exit}' <<< "$metrics_output")
        fi
    fi

    encoded_records+=("$(printf '%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s' \
        "$pid" "$port" "$rss_kb" "$vsz_kb" "$vmm_status" \
        "$vmm_reserved" "$vmm_committed" "$vmm_peak" "$vmm_denied" "${cmd:-}")")
done

export MEASURE_VMM_JSON_MODE="$json_mode"
export MEASURE_VMM_METRICS_MODE="$metrics_mode"
export MEASURE_VMM_TIMESTAMP="$timestamp"
export MEASURE_VMM_MEM_TOTAL_BYTES="$mem_total_bytes"
export MEASURE_VMM_MEM_AVAILABLE_BYTES="$mem_available_bytes"

if (( ${#encoded_records[@]} > 0 )); then
    records_text=$(printf '%s\n' "${encoded_records[@]}")
else
    records_text=""
fi
export MEASURE_VMM_RECORDS="$records_text"

python3 - <<'PY'
import json
import os
import sys

json_mode = os.environ.get("MEASURE_VMM_JSON_MODE") == "1"
metrics_mode = os.environ.get("MEASURE_VMM_METRICS_MODE") == "1"
timestamp = os.environ.get("MEASURE_VMM_TIMESTAMP", "")
mem_total = int(os.environ.get("MEASURE_VMM_MEM_TOTAL_BYTES", "0") or 0)
mem_available = int(os.environ.get("MEASURE_VMM_MEM_AVAILABLE_BYTES", "0") or 0)

def to_int(value):
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except ValueError:
        return None

processes = []
for line in os.environ.get("MEASURE_VMM_RECORDS", "").splitlines():
    if not line:
        continue
    fields = line.split("\x1f")
    if len(fields) != 10:
        continue
    pid_s, port_s, rss_kb, vsz_kb, vmm_status, reserved, committed, peak, denied, cmd = fields
    try:
        pid = int(pid_s)
        port = int(port_s)
        rss_bytes = int(rss_kb) * 1024
        vsz_bytes = int(vsz_kb) * 1024
    except ValueError:
        continue
    if vmm_status == "1":
        vmm = {
            "bare_vmm_reserved_virtual_bytes": to_int(reserved),
            "bare_vmm_committed_physical_bytes": to_int(committed),
            "bare_vmm_peak_committed_bytes": to_int(peak),
            "bare_vmm_denied_total": to_int(denied),
        }
    else:
        vmm = None
    processes.append({
        "pid": pid,
        "port": port,
        "rss_bytes": rss_bytes,
        "vsz_bytes": vsz_bytes,
        "vmm": vmm,
        "cmd": cmd,
    })

total_rss = sum(p["rss_bytes"] for p in processes)

if json_mode:
    json.dump({
        "timestamp": timestamp,
        "mem_total_bytes": mem_total,
        "mem_available_bytes": mem_available,
        "total_rss_bytes": total_rss,
        "processes": processes,
    }, sys.stdout, indent=2)
    sys.stdout.write("\n")
    sys.exit(0)

def gib(n):
    return n / (1024 ** 3)

print(f"Timestamp: {timestamp}")
print(f"MemTotal: {gib(mem_total):.3f} GiB")
print(f"MemAvailable: {gib(mem_available):.3f} GiB")
if not processes:
    print("no live bare serve processes found")
    sys.exit(0)

if metrics_mode:
    print(f"{'PID':>6} {'PORT':>6} {'RSS(GiB)':>10} {'VSZ(GiB)':>10} {'VMM_RES(GiB)':>14} {'VMM_COM(GiB)':>14} {'VMM_PEAK(GiB)':>14} {'DENIED':>8}")
    for p in processes:
        if p["vmm"] is None:
            print(f"{p['pid']:>6} {p['port']:>6} {gib(p['rss_bytes']):>10.3f} {gib(p['vsz_bytes']):>10.3f} {'n/a':>14} {'n/a':>14} {'n/a':>14} {'n/a':>8}")
        else:
            v = p["vmm"]
            def fmt(key):
                val = v.get(key)
                return f"{gib(val):.3f}" if val is not None else "n/a"
            denied = v.get("bare_vmm_denied_total")
            print(f"{p['pid']:>6} {p['port']:>6} {gib(p['rss_bytes']):>10.3f} {gib(p['vsz_bytes']):>10.3f} "
                  f"{fmt('bare_vmm_reserved_virtual_bytes'):>14} {fmt('bare_vmm_committed_physical_bytes'):>14} "
                  f"{fmt('bare_vmm_peak_committed_bytes'):>14} {str(denied) if denied is not None else 'n/a':>8}")
else:
    print(f"{'PID':>6} {'PORT':>6} {'RSS(GiB)':>10} {'VSZ(GiB)':>10}")
    for p in processes:
        print(f"{p['pid']:>6} {p['port']:>6} {gib(p['rss_bytes']):>10.3f} {gib(p['vsz_bytes']):>10.3f}")

print(f"TOTAL RSS: {gib(total_rss):.3f} GiB")
PY
