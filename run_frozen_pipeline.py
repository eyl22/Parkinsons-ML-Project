#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pipeline_config as cfg


@dataclass
class Stage:
    key: str
    label: str
    script: str
    enabled: bool
    optional: bool = False


def project_root() -> Path:
    return Path(cfg.PROJECT_ROOT).resolve()


def python_executable() -> str:
    return cfg.PYTHON_EXECUTABLE or sys.executable


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def stage_definitions() -> list[Stage]:
    return [
        Stage("step1", "Step 1 pathway burden build", cfg.SCRIPTS["step1"], cfg.RUN_STEP1),
        Stage("step2", "Step 2 clinical integration", cfg.SCRIPTS["step2"], cfg.RUN_STEP2),
        Stage("step3", "Step 3 subtype discovery", cfg.SCRIPTS["step3"], cfg.RUN_STEP3),
        Stage("step4_primary", "Step 4 primary clinical analysis", cfg.SCRIPTS["step4_primary"], cfg.RUN_STEP4_PRIMARY),
        Stage("step5", "Step 5 stability analysis", cfg.SCRIPTS["step5"], cfg.RUN_STEP5),
        Stage("step6_locked_model", "Step 6A locked subtype assignment model", cfg.SCRIPTS["step6_locked_model"], cfg.RUN_STEP6_LOCKED_MODEL),
        Stage("step6_alphagenome", "Step 6 AlphaGenome branch", cfg.SCRIPTS["step6_alphagenome"], cfg.RUN_STEP6_ALPHAGENOME, optional=True),
        Stage("step6_orthogonal_biovalidation", "Orthogonal biological validation", cfg.SCRIPTS["step6_orthogonal_biovalidation"], cfg.RUN_ORTHOGONAL_BIOVALIDATION, optional=True),
    ]


def load_script_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def run_sanity_checks(root: Path) -> list[str]:
    messages: list[str] = []
    for script_name, snippets in getattr(cfg, "SANITY_TEXT_CHECKS", {}).items():
        script_path = root / script_name
        if not script_path.exists():
            messages.append(f"[WARN] Sanity check skipped; file not found: {script_name}")
            continue
        text = load_script_text(script_path)
        for snippet in snippets:
            if snippet not in text:
                messages.append(
                    f"[WARN] Expected text not found in {script_name}: {snippet!r}. "
                    "The frozen config may not match the hardcoded script internals yet."
                )
    return messages


def create_aliases(root: Path) -> list[str]:
    notes: list[str] = []
    if not getattr(cfg, "ALLOW_COMPATIBILITY_ALIASES", False):
        return notes

    for src_name, alias_name in getattr(cfg, "COMPATIBILITY_ALIASES", []):
        src = root / src_name
        alias = root / alias_name
        if not src.exists():
            continue
        if src.resolve() == alias.resolve() if alias.exists() else False:
            continue
        try:
            if alias.exists():
                alias.unlink()
            shutil.copy2(src, alias)
            notes.append(f"[ALIAS] {alias.name} <- {src.name}")
        except Exception as e:
            notes.append(f"[WARN] Failed to create alias {alias.name} from {src.name}: {e}")
    return notes


def verify_enabled_scripts(root: Path, stages: Iterable[Stage]) -> list[str]:
    errors: list[str] = []
    for stage in stages:
        if not stage.enabled:
            continue
        path = root / stage.script
        if not path.exists():
            errors.append(f"Missing script for enabled stage '{stage.label}': {path}")
    return errors


def print_plan(root: Path, stages: Iterable[Stage]) -> None:
    print("\n================ FROZEN PIPELINE PLAN ================")
    print(f"Project root                 : {root}")
    print(f"Python executable            : {python_executable()}")
    print(f"Frozen final k               : {cfg.FINAL_K}")
    print(f"Random seed                  : {cfg.RANDOM_STATE}")
    print(f"High-confidence threshold    : {cfg.HIGH_CONFIDENCE_THRESHOLD}")
    print(f"Primary Step 4 script        : {cfg.PRIMARY_STEP4_SCRIPT}")
    print(f"External validation          : standalone ({cfg.STANDALONE_EXTERNAL_VALIDATION_SCRIPT})")
    print("\nEnabled stages:")
    for stage in stages:
        if stage.enabled:
            suffix = " (optional)" if stage.optional else ""
            print(f"- {stage.label}: {stage.script}{suffix}")
    print("======================================================\n")


def run_stage(root: Path, stage: Stage, dry_run: bool) -> dict:
    script_path = root / stage.script
    cmd = [python_executable(), str(script_path)]

    result = {
        "stage_key": stage.key,
        "stage_label": stage.label,
        "script": stage.script,
        "started_at": now_iso(),
        "command": cmd,
        "returncode": None,
        "status": "pending",
    }

    print(f"\n>>> {stage.label}")
    print("Command:", " ".join(cmd))

    if dry_run:
        result["status"] = "dry_run"
        result["finished_at"] = now_iso()
        return result

    completed = subprocess.run(cmd, cwd=root)
    result["returncode"] = completed.returncode
    result["finished_at"] = now_iso()
    result["status"] = "ok" if completed.returncode == 0 else "failed"
    return result


def write_manifest(root: Path, run_summary: dict) -> Path:
    out_path = root / cfg.MANIFEST_FILENAME
    out_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen PD subtype pipeline in order.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and commands without executing scripts.")
    parser.add_argument("--skip-aliases", action="store_true", help="Do not create compatibility copies between stages.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep going even if a stage fails.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = project_root()
    stages = stage_definitions()

    print_plan(root, stages)

    script_errors = verify_enabled_scripts(root, stages)
    if script_errors:
        for err in script_errors:
            print(f"[ERROR] {err}")
        return 1

    sanity_messages = run_sanity_checks(root)
    for msg in sanity_messages:
        print(msg)

    run_summary = {
        "started_at": now_iso(),
        "project_root": str(root),
        "python_executable": python_executable(),
        "frozen_choices": {
            "FINAL_K": cfg.FINAL_K,
            "RANDOM_STATE": cfg.RANDOM_STATE,
            "HIGH_CONFIDENCE_THRESHOLD": cfg.HIGH_CONFIDENCE_THRESHOLD,
            "PRIMARY_STEP4_SCRIPT": cfg.PRIMARY_STEP4_SCRIPT,
            "STANDALONE_EXTERNAL_VALIDATION_SCRIPT": cfg.STANDALONE_EXTERNAL_VALIDATION_SCRIPT,
        },
        "canonical_files": cfg.CANONICAL_FILES,
        "stages": [],
        "alias_notes": [],
        "sanity_messages": sanity_messages,
        "notes": [
            "External validation is intentionally excluded from the frozen core runner and should be run separately as a standalone validation analysis."
        ],
    }

    if not args.skip_aliases:
        alias_notes = create_aliases(root)
        run_summary["alias_notes"].extend(alias_notes)
        for note in alias_notes:
            print(note)

    stop_on_error = cfg.STOP_ON_ERROR and (not args.continue_on_error)

    for stage in stages:
        if not stage.enabled:
            continue

        stage_result = run_stage(root, stage, dry_run=args.dry_run)
        run_summary["stages"].append(stage_result)

        if not args.skip_aliases:
            alias_notes = create_aliases(root)
            run_summary["alias_notes"].extend(alias_notes)
            for note in alias_notes:
                print(note)

        if stage_result["status"] == "failed" and stop_on_error:
            print(f"[STOP] Stage failed and STOP_ON_ERROR is enabled: {stage.label}")
            break

    run_summary["finished_at"] = now_iso()
    manifest_path = write_manifest(root, run_summary)
    print(f"\nManifest written to: {manifest_path}")

    failed = [s for s in run_summary["stages"] if s["status"] == "failed"]
    if failed:
        print("\nPipeline finished with failures.")
        return 1

    print("\nPipeline finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
