#!/usr/bin/env bash
# Keep the Ubuntu solver separate from the preparation machine's dpkg state.
set -euo pipefail
mode=$1
cd "$2"
root=$PWD
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/lists/partial" "$work/empty"
export APT_CONFIG="$work/apt.conf"
cat > "$APT_CONFIG" <<EOF
Dir::Etc::Parts "$work/empty";
Dir::Etc::Main "-";
Dir::Etc::sourcelist "$work/sources.list";
Dir::Etc::sourceparts "-";
Dir::State::lists "$work/lists/";
Dir::Cache::pkgcache "";
Dir::Cache::srcpkgcache "";
APT::Architecture "arm64";
APT::Architectures { "arm64"; };
Acquire::Languages "none";
Acquire::Retries "3";
EOF
if [[ "$mode" != install ]]; then
  touch "$work/status"
  echo "Dir::State::status \"$work/status\";" >> "$APT_CONFIG"
fi
tools=(fio stress-ng iperf3 nvme-cli ipmitool numactl rdma-core ibverbs-utils
       ethtool pciutils dmidecode openmpi-bin libopenmpi-dev gcc g++ make cmake
       iproute2 iputils-ping libnuma-dev libibverbs-dev librdmacm-dev libpci-dev libibumad-dev
       python3 openssh-client lshw kmod)
dcgm=(datacenter-gpu-manager-4-core datacenter-gpu-manager-4-multinode-cuda13
      datacenter-gpu-manager-4-proprietary-cuda13)
for i in "${!dcgm[@]}"; do dcgm[i]+="=1:4.8.0-2"; done
if [[ "$mode" == download ]]; then
  for suite in noble noble-updates noble-security; do
    echo "deb [arch=arm64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] ${UBUNTU_PORTS:-https://ports.ubuntu.com/ubuntu-ports} $suite main universe"
  done > "$work/sources.list"
  mkdir -p apt_arm64/partial
  apt-get update --error-on=any
  apt-get -y --download-only --no-install-recommends -o Dir::Cache::archives="$root/apt_arm64/" \
      install "${tools[@]}" ./debs/dcgm/*.deb
  rm -f apt_arm64/lock
  apt-ftparchive packages apt_arm64 > Packages
  apt-ftparchive packages debs/dcgm >> Packages
  exit 0
fi
# No network sources, including during the actual installation.
printf 'deb [trusted=yes arch=arm64] file:%s ./\n' "${root// /%20}" > "$work/sources.list"
apt-get update --error-on=any
args=(--no-remove --no-install-recommends install "${dcgm[@]}" "${tools[@]}")
apt-get -s "${args[@]}"
if [[ "$mode" == install ]]; then
  DEBIAN_FRONTEND=noninteractive apt-get -y "${args[@]}"
fi
