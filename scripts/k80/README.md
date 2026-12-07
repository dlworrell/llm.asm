# K80 live test image

A bootable image for the first tests on the Tesla K80s ([`00-engine/PORTING_SM37.md`](../../00-engine/PORTING_SM37.md), step 5). It boots from a USB stick, or as a virtual machine's disk, on UEFI. It holds:

- Debian 12's Linux kernel;
- NVIDIA driver 470.256.02, the last driver for Kepler, from Debian's `nvidia-tesla-470` packages;
- CUDA 11.4's `deviceQuery`, `bandwidthTest` and `p2pBandwidthLatencyTest`, built for `sm_37` only;
- BusyBox, and the kit: `kit.sh` and `guard.sh`.

Nothing from llm.asm runs on the cards yet. That needs the driver path of step 6.

## What it does

`kit.sh` runs once the image has booted. What it does depends on what is on PCIe, and on `GATE.TXT`:

| On PCIe | `GATE.TXT` | What the kit does | Result |
|---|---|---|---|
| no Tesla K80 | any | **Rehearsal.** Loads the NVIDIA driver to check that it links against the kernel (with no GPU, it must refuse with "No such device"), and checks that `nvidia-smi` and the samples start. If another NVIDIA card is present, it loads no driver and starts no program. | `REHEARSAL-OK` |
| Tesla K80 | not every line set | **Stops.** Loads no driver and runs no test, and says to switch the enclosure off. | `GATE-CLOSED` |
| Tesla K80 | every line set | Waits for an `OK` line from the fan controller, then loads the driver and starts the guard. Applies the power cap to the K80 GPUs only, then runs `nvidia-smi -q`, `deviceQuery`, `bandwidthTest` on each GPU and `p2pBandwidthLatencyTest`. | `TESTS-PASSED`, `TESTS-FAILED`, `STOPPED` or `TESTS-STOPPED` |

The NVIDIA kernel modules are not in `/lib/modules`. `nvidia-smi` and the CUDA library load the driver themselves when they find none, so the modules are kept in `/opt/k80/modules`, and only `kit.sh` loads them, after the checks above.

**The guard** (`guard.sh`, plan section 4) runs from the moment the driver loads until the machine is switched off. Once a second it reads every GPU's temperature and power and appends them to `guard.csv`. It trips if any of these happens:

- `nvidia-smi` fails;
- a GPU reaches `temp_limit_c`, or reports no temperature;
- the fan controller reports `FAULT`, or sends no `OK` line for `fan_heartbeat_s` seconds.

On a trip it stops the tests, writes `GUARD-TRIP.TXT` and switches the machine off. In a virtual machine that switches off the guest only: the cards stay powered, and the host's own fan control is what keeps them safe. On bare metal it switches the Mac Pro off. Whether the enclosure then loses power too is one of the checks under the hardware gate. The guard is an extra margin, not a substitute for verified cooling.

## The K80KIT partition

The image has a third partition, FAT32, labelled `K80KIT`. A Mac shows it as a disk once the image is written to a stick. It holds:

- **`GATE.TXT`**, the hardware gate (plan section 6). Every line must be set before the kit touches a K80:
  - `fan_control_verified=yes` and `cubix_power_qualified=yes`, only once the owner's build plan clears them;
  - `temp_limit_c`, between 40 and 95 and below the "GPU Slowdown Temp" that `nvidia-smi` reports (the kit checks);
  - `power_limit_w`, the cap for each GPU;
  - `fan_serial` and `fan_heartbeat_s`, the fan controller's port and how long it may stay silent.

  The template ships with the first two at `no` and the two limits empty.
- **`KIT.CFG`**: `after=shell` stays at a prompt when the kit has finished; `after=poweroff` switches the machine off.
- **`RESULTS/<date>-<time>-<boot id>/`**, one folder per run:
  - `SUMMARY.TXT` and `kit.log`;
  - `system.txt` (CPU, memory, kernel command line), `lspci-vvv.txt` (PCIe links and BARs) and `dmesg.txt`;
  - a copy of `GATE.TXT`, and `BUILDINFO.TXT` with the package versions;
  - each test's output, `guard.csv` and, after a trip, `GUARD-TRIP.TXT`.

If the kit finds no `K80KIT` partition, for example when the image is attached as a CD, the gate counts as not cleared. Results then stay in memory, and the kit still prints them on screen.

**The fan controller** must appear as a USB serial port (`/dev/ttyACM0` for an RP2040 with USB CDC). It must print a line that starts with `OK` at least every `fan_heartbeat_s` seconds, and a line that starts with `FAULT` on any fault. A port that closes counts as a fault. In a virtual machine, pass the controller's USB device through to the guest.

## Build

You need Docker (or Podman) on any machine; on a Mac, Docker Desktop. Both build stages run in `linux/amd64` containers, so on an Apple silicon Mac they run under emulation and take longer.

```sh
git clone https://github.com/dlworrell/llm.asm && cd llm.asm
scripts/k80/mklive.sh            # writes build/k80/k80-live.iso, about 200 MB
```

- **Stage 1** (`stage-samples.sh`, in `ubuntu:20.04`) builds the three CUDA samples. It uses NVIDIA's CUDA 11.4 `nvcc` and runtime, checked against the SHA-256 in NVIDIA's `redistrib_11.4.4.json`, and `NVIDIA/cuda-samples` at tag `v11.4.1`, checked against its commit. CUDA 11.4 cannot parse the C library headers of newer systems, and Ubuntu 20.04 is one it supports.
- **Stage 2** (`stage-live.sh`, in `debian:bookworm`) installs the kernel and the driver packages, then builds the driver's module for that kernel with DKMS. It packs the initramfs, then builds the ISO.
  - The ISO's layout follows [`scripts/mkiso.sh`](../mkiso.sh): GRUB from `grub-mkstandalone` on an EFI system partition, and `xorriso`.
  - Here the partitions are in a GPT, so the ISO also works as a USB stick, and a third partition holds `K80KIT`.

`K80_ENGINE=podman` chooses Podman. `K80_CA_BUNDLE=FILE` adds a CA bundle inside the containers, for networks that intercept TLS.

**Keep the image to yourself.** It holds NVIDIA's driver and CUDA runtime, so do not publish or share it. The CI job builds it and keeps nothing.

## Rehearse without a GPU

The image runs on any x86-64 virtual machine with UEFI. A rehearsal must end with `Result: REHEARSAL-OK`.

- **On Linux:** `scripts/k80/rehearse.sh` boots the image in QEMU as a USB stick. It uses a `q35` machine, OVMF and a `Westmere` CPU (the Mac Pro 5,1's), and sets `after=poweroff`. It then copies the results to `build/k80/rehearsal/` and checks them. It needs `qemu-system-x86_64`, `ovmf`, `mtools`, `fdisk` and `python3`.
- **On the M2 Mac, with UTM:** make a new virtual machine with **Emulate**, operating system **Linux** (or Other), architecture **x86_64**.
  - **System:** the Q35 machine and the Westmere CPU model (`Westmere`, or `Westmere-v2`, which only adds IBRS); leave UEFI boot on; 2 GB of memory is enough.
  - **CPU flags:** force none. The Westmere model already has what the Mac Pro's Xeons have and the kit could use: SSE to SSE4.2, SSSE3, POPCNT, AES-NI and PCLMULQDQ. Never force a flag the Mac Pro lacks, such as `sse4a` (AMD only), or AVX and anything newer: the rehearsal would then pass with code that fails on the Mac Pro. The results' `system.txt` lists the flags the kit saw.
  - **No K80 in UTM:** UTM emulates a whole PC and cannot reach a physical card, so a UTM run is always a rehearsal. The K80 test runs on the Mac Pro itself (below).
  - **Disk:** add a copy of `k80-live.iso` as a USB drive, by importing it as a disk image, rather than as a CD, so that the kit can write its results.
  - Emulation is slow: allow a few minutes to boot.
  - UTM's menus change between versions, so the names above may differ.

## Write a stick

On macOS, with the stick plugged in. Find its disk number first: `dd` overwrites whatever disk it is given.

```sh
diskutil list                                   # find the stick, e.g. /dev/disk4
diskutil unmountDisk /dev/disk4
sudo dd if=build/k80/k80-live.iso of=/dev/rdisk4 bs=4m
diskutil eject /dev/disk4
```

Plug it back in: the `K80KIT` disk appears, with `GATE.TXT` and `KIT.CFG`.

## Run it on the K80 host

There are two routes, both on the Mac Pro 5,1 with the expansion enclosure.

- **In the Proxmox guest** (the plan's set-up, section 3: `q35`, OVMF, the GPUs passed through). Give the guest a copy of the image as a disk, plus the fan controller's USB device, and boot from it. A guest with no GPU passed through gives a rehearsal.
- **On bare metal.** Boot the Mac Pro from the stick: hold Option at power-on and pick "EFI Boot". That needs a graphics card that shows the Mac's boot screen; without one, set the stick as the next boot disk from the running system. The menu's second entry adds the kernel option `pci=realloc`, for when the kernel cannot place the cards' large memory windows (BARs). The third starts a shell and runs nothing.

The **Shell only** entry, and the prompt after a run, give a BusyBox shell. `poweroff` there switches the machine off.

## Tests

`test_kit.py` runs `kit.sh` and `guard.sh` under BusyBox, against stub programs and a named pipe that stands in for the fan controller. It checks:

- every closed-gate case loads nothing;
- a silent or faulty fan controller stops the kit before the driver loads;
- the power cap and the tests cover the K80 GPUs only;
- the guard trips on temperature, on a missing temperature, on a fan fault and on a silent fan controller.

```sh
cd scripts/k80 && python3 -m unittest -v test_kit      # needs busybox
```

The `k80-live` workflow runs these tests, then builds the image and rehearses it in QEMU.
