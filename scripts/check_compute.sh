#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob
export LC_ALL=C

printf 'CPU and memory\n'
printf 'Logical CPUs available to this job: %s\n' "$(nproc)"
lscpu
free -h

printf '\nPCI display and compute devices\n'
found_pci_device=false
for device in /sys/bus/pci/devices/*; do
    [[ -r "$device/class" ]] || continue
    read -r device_class < "$device/class"
    # Display controllers, coprocessors, and processing accelerators.
    case "$device_class" in
        0x03* | 0x0b40* | 0x12*) ;;
        *) continue ;;
    esac
    found_pci_device=true
    pci_address=${device##*/}
    printf '%s class=%s vendor=%s device=%s\n' \
        "$pci_address" "$device_class" "$(<"$device/vendor")" "$(<"$device/device")"
    if command -v lspci >/dev/null; then
        lspci -nnk -s "$pci_address" || true
    fi
done
if ! $found_pci_device; then
    printf 'No matching PCI devices visible.\n'
fi

printf '\nGPU and accelerator device nodes\n'
found_device_node=false
for device in /dev/dri/renderD* /dev/nvidia* /dev/kfd /dev/accel/accel* /dev/dxg; do
    [[ -c "$device" ]] || continue
    found_device_node=true
    if [[ -r "$device" && -w "$device" ]]; then
        printf '%s (read/write available to this user)\n' "$device"
    else
        printf '%s (this user lacks read or write access)\n' "$device"
    fi
done
if ! $found_device_node; then
    printf 'No matching device nodes visible.\n'
fi

printf '\nPreinstalled runtime probes\n'
run_probe() {
    printf '\n%s\n' "$*"
    if command -v "$1" >/dev/null; then
        timeout 5s "$@" 2>&1 || printf 'Probe exited with status %s.\n' "$?"
    else
        printf '%s is not installed.\n' "$1"
    fi
}

run_probe nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
run_probe amd-smi list
run_probe rocm-smi --showproductname
run_probe clinfo -l
run_probe vulkaninfo --summary
run_probe sycl-ls
