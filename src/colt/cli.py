# MIT License
#
# Copyright (c) 2026 ETEGENT TECHNOLOGIES, LTD.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject
# to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
# BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
# ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from . import __version__
from .api import filter
from .config import load_colt_cfg

app = typer.Typer(no_args_is_help=True, context_settings={"help_option_names": ["-h", "--help"]})

console = Console()
err_console = Console(stderr=True)


@app.callback(invoke_without_command=True)
def version_callback(
    version: bool = typer.Option(None, "--version", "-V", help="Print the current version of COLT", is_eager=True),
):
    """COrrective Lens for Testing (COLT) corrects object detection GT and predictions to account for label noise."""
    if version:
        console.print(f"Colt version: {__version__}")
        raise typer.Exit()


@app.command(name="filter", help="Run a COLT filtering pipeline")
def run_filter(
    *,
    ground_truth: Annotated[Path, typer.Option("--truth", "-t", help="Path to ground truth COCO.")],
    predictions: Annotated[Path, typer.Option("--predictions", "-p", help="Path to predictions COCO.")],
    config_path: Annotated[
        str | None,
        typer.Option(
            "--config",
            "-c",
            help=(
                "Path to the config file, or a URI of the form `colt:<path>` which refers to builtin configs from the"
                " `colt.config` module. E.g., `colt:default_config.py` refers to `colt.config.default_config`."
            ),
        ),
    ] = None,
    drop_threshold: Annotated[
        float,
        typer.Option("--drop-threshold", "-d", help="Drop probability greater than or equal to this threshold"),
    ] = 0.5,
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out-dir",
            "-o",
            default_factory=Path.cwd,
            help="Directory to write filtered JSON outputs to. If not provided, the current working directory is used.",
        ),
    ],
    stdout: Annotated[
        bool,
        typer.Option(
            "--stdout",
            "-s",
            help=(
                "Flag to print filtered JSON to stdout instead of writing files. This has the form"
                " `{'truth': <COCO>, 'predictions': <COCO>}`."
            ),
        ),
    ] = False,
):
    """Run the Colt filtering pipeline.

    You can refer to default config files using the `colt:<config_name>.py` syntax.

    Args:
        ground_truth: Path to the ground truth COCO JSON file.
        predictions: Path to the predictions COCO JSON file.
        config_path: Path to a python config file containing DataConfig and FilterConfig. Alternatively, a URI of the
            form `colt:<path/config.py>` which refers to a builtin config from the `colt.config` module. For instance,
            `"colt:default_config.py"` refers to `colt.config.default_config`.
        drop_threshold: Probability threshold used to drop annotations.
        out_dir: Optional directory to write out filtered truth and prediction JSON file where specified.
        stdout: Option to dump the contents of the filtered truth and prediction JSON files to stdout.
            The output structure is a JSON object like {"truth": <truth COCO>, "predictions": <predictions COCO>}.
    """
    user_display_console = err_console if stdout else console

    data_cfg, filter_cfg = load_colt_cfg(config_path, user_display_console)

    out_truth, out_preds = filter(
        ground_truth_gc=ground_truth,
        prediction_gc=predictions,
        data_config=data_cfg,
        filter_config=filter_cfg,
        drop_threshold=drop_threshold,
        dry_run=False,
    )

    if stdout:
        wrapper = {
            "truth": out_truth.to_dict(none_fields_stripped=True),
            "predictions": out_preds.to_dict(none_fields_stripped=True),
        }
        console.print_json(data=wrapper, indent=None, highlight=False)
        user_display_console.print("Output written to stdout")
        raise typer.Exit(0)

    output_dir = out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    out_truth_file = output_dir / "filtered_truth.json"
    out_pred_file = output_dir / "filtered_predictions.json"

    out_truth.to_json_file(str(out_truth_file))
    out_preds.to_json_file(str(out_pred_file))

    user_display_console.print("Filtering Complete")
    user_display_console.print(f"Filtered truth saved to: {out_truth_file.resolve()}")
    user_display_console.print(f"Filtered predictions saved to: {out_pred_file.resolve()}")


def main():
    """Entry point for the COLT cli."""
    app()


if __name__ == "__main__":
    app()
