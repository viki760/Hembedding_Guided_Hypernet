import atexit
import logging
import os
import shutil
import subprocess
from argparse import Namespace
from glob import has_magic

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from src.main_func.main import main
from torch.utils.tensorboard import SummaryWriter
from tqdm.contrib.logging import logging_redirect_tqdm

logger = logging.getLogger(__name__)


def copy_files_with_structure(src_dir, dest_dir, file_extensions: list[str]):
    """
    Copy files with a specific extension from src_dir to dest_dir,
    maintaining the original subdirectory structure.

    :param src_dir: Source directory to search files
    :param dest_dir: Destination directory to copy files
    :param file_extension: File extension to filter (e.g., '.txt')
    """
    for root, _, files in os.walk(src_dir):
        for file in files:
            if any(file.endswith(ext) for ext in file_extensions):
                # Construct the full file paths
                source_file_path = os.path.join(root, file)
                relative_path = os.path.relpath(root, src_dir)
                dest_subdir = os.path.join(dest_dir, relative_path)

                # Ensure the destination subdirectory exists
                os.makedirs(dest_subdir, exist_ok=True)
                # Copy the file
                shutil.copy2(source_file_path, dest_subdir)
                print(f"Copied: {source_file_path} to {dest_subdir}")


def backup_source_code():
    src_dir = get_original_cwd()
    dest_dir = "./_code_backup"
    os.makedirs(dest_dir, exist_ok=True)

    folder_names = ["src", "conf"]
    file_extensions = [".py", ".yaml"]

    # Handle first-level files and directories
    for item in os.listdir(src_dir):
        item_path = os.path.join(src_dir, item)

        if os.path.isfile(item_path) and any(
            item.endswith(ext) for ext in file_extensions
        ):
            shutil.copy2(item_path, dest_dir)
            print(f"Copied file: {item_path} to {dest_dir}")

        elif os.path.isdir(item_path) and item in folder_names:
            # Copy only the `src` and `conf` folders
            dest_folder_path = os.path.join(dest_dir, item)
            os.makedirs(dest_folder_path, exist_ok=True)
            print(f"Processing folder: {item_path}")

            copy_files_with_structure(item_path, dest_folder_path, file_extensions)


# Start TensorBoard in the background
def start_tensorboard(cwd="./", logdir="runs"):
    # command = ["tensorboard", "--logdir", logdir, "--host", "localhost", "--port", "6006"]
    print("Starting tensorboard")
    log_dir_path = os.path.join(cwd, logdir)
    print('tensorboard --logdir="{}"'.format(log_dir_path.replace(" ", r"\\ ")))
    command = ["tensorboard", "--logdir", logdir]
    # Start TensorBoard as a non-blocking process
    process = subprocess.Popen(command)

    def cleanup():
        print("Cleaning up...")
        if process.poll() is None: 
            process.kill()
            process.wait()

    atexit.register(cleanup)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def run(cfg: DictConfig) -> None:
    output_dir = HydraConfig.get().runtime.output_dir
    print(f"=== `{os.path.abspath(output_dir)}` ===")
    print("=== config ===")
    print(OmegaConf.to_yaml(cfg))
    print("=== config ===")

    if has_magic(output_dir):
        raise ValueError("output_dir should not contain any magic characters")

    backup_source_code()

    args = Namespace()
    args.cfg = cfg
    args.tb_logger = SummaryWriter()
    args.emb_reg = True

    start_tensorboard(cwd=output_dir)

    # with logging_redirect_tqdm(loggers=[logger]):
    with logging_redirect_tqdm():  # It's the root logger that Hydra is redirecting
        main(args)

    args.tb_logger.close()
    for handler in logger.root.handlers:
        handler.flush()
        handler.close()


if __name__ == "__main__":
    run()
