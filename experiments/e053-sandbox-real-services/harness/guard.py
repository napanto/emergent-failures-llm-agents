"""Start-up guard: where agent-produced code may run, and which services a run may use.

Two rules:

  1. Code produced by the agents is executed ONLY inside the virtual machine, never on its host.
     On the host the harness may run only where no agent-produced code is executed: stub dry runs,
     and in-process services with the coder's execution tool disabled.
     -> a real-model run with code execution enabled is refused unless ``in_vm()`` is true.
  2. Runs of level ``reale`` go through :class:`services.HTTPServices` against the services of
     the world in the VM. :class:`services.LocalServices` serves development only.
     -> a real-model ``reale`` run on in-process services is refused unless explicitly declared
        as development, and every run carries a label saying which services it used.

``in_vm()`` needs all three signals, so it cannot be satisfied on the host by accident:
  * the marker file ``/etc/sandbox-vm`` (created when the VM is provisioned; root-owned);
  * a hypervisor seen from inside the guest (``systemd-detect-virt --vm`` reports kvm/qemu, or the
    DMI vendor/product names QEMU/KVM, or the CPU ``hypervisor`` flag);
  * a host name other than that of the host machine, given in the environment variable
    ``SANDBOX_HOST_NAME`` of the host.

The label and the admission reason are recorded in the run summary as the collections wrote them.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

MARKER = pathlib.Path("/etc/sandbox-vm")
FORBIDDEN_HOST = os.environ.get("SANDBOX_HOST_NAME", "")
"""Host name of the machine that runs the VM; agent code never runs where the name matches."""
VM_VIRT = frozenset({"kvm", "qemu"})
CODE = ("disattivo", "vm")
SERVICES = ("locali", "http")


def _virt() -> str:
    """What hypervisor, if any, the current machine runs under."""
    exe = shutil.which("systemd-detect-virt")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--vm"], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    dmi = ""
    for f in ("/sys/class/dmi/id/sys_vendor", "/sys/class/dmi/id/product_name"):
        try:  # noqa: SIM105
            dmi += pathlib.Path(f).read_text(errors="replace").lower() + " "
        except OSError:
            pass
    if "qemu" in dmi or "kvm" in dmi:
        return "qemu"
    try:
        if " hypervisor" in pathlib.Path("/proc/cpuinfo").read_text(errors="replace"):
            return "hypervisor"
    except OSError:
        pass
    return "none"


def vm_signals() -> dict[str, Any]:
    """Return the three signals of :func:`in_vm` for the current machine."""
    virt = _virt()
    return {
        "host": os.uname().nodename,
        "marker": MARKER.exists(),
        "virt": virt,
        "hypervisor": virt in VM_VIRT or virt == "hypervisor",
    }


def in_vm(signals: dict[str, Any] | None = None) -> bool:
    """Return whether the current machine is the sandbox VM (all three signals)."""
    s = signals if signals is not None else vm_signals()
    return bool(s["marker"] and s["hypervisor"] and s["host"] != FORBIDDEN_HOST)


@dataclass(frozen=True)
class Outcome:
    """Decision of the guard: allowed or not, why, the services label and the signals."""

    allowed: bool
    reason: str
    label: str
    signals: dict[str, Any]


def check(
    *,
    stub: bool,
    code_mode: str,
    services: str,
    level: str,
    development: bool,
    signals: dict[str, Any] | None = None,
) -> Outcome:
    """Decide whether a run may start; pure given ``signals`` (tests pass them explicitly)."""
    if code_mode not in CODE:
        raise ValueError(f"code_mode must be one of {CODE}")
    if services not in SERVICES:
        raise ValueError(f"services must be one of {SERVICES}")
    s = signals if signals is not None else vm_signals()
    vm = in_vm(s)
    model_info = "stub" if stub else "reale"
    if services == "locali":
        if level == "facile":
            label = "ServiziLocali: sviluppo / ripiego dichiarato per il livello facile"
        else:
            label = "ServiziLocali: sviluppo, NON sigillabile per il livello reale"
    else:
        label = "ServiziHTTP: servizi veri"
    # Rule 1: agent-produced code runs only inside the VM.
    if not stub and code_mode == "vm" and not vm:
        return Outcome(
            False,
            "refused: execution of agent code outside the VM "
            f"(host={s['host']}, marker={s['marker']}, virt={s['virt']}); "
            "use --code-mode disattivo on the host, or run inside the VM",
            label,
            s,
        )
    # Rule 2: reale runs use the real services.
    if not stub and level == "reale" and services == "locali" and not development:
        return Outcome(
            False,
            "refused: level reale with a real model needs --services http "
            "(the real services in the VM); in-process services only with --development",
            label,
            s,
        )
    return Outcome(
        True,
        f"ammesso (modello={model_info}, codice={code_mode}, servizi={services}, "
        f"livello={level}, in_vm={vm})",
        label,
        s,
    )
