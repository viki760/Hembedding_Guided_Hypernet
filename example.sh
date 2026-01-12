
# configure and run experiment with H-embedding guided hypernet
# you may either set config parameters in conf/config.yaml or override them via command line arguments below
python run.py learning.epoch=75 dataset.num_tasks=5 dataset.num_classes_per_task=40 model.beta=0.01 seed=42


