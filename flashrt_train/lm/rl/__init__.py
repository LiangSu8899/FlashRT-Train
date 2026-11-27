"""Reinforcement learning of a language-model policy that uses robots, as one pipeline: the loop around the native
decoder (flashrt_train.lm) that runs episodes in simulation and keeps what the update needs.

The recipe and the conversation are PEAR's (https://github.com/mit-han-lab/pear, Apache-2.0; see NOTICE): an
environment family's simulator answers each action with the robot's quantities and camera frames, the model ends
each answer with one fenced json block. Nothing here depends on a training framework: the loop is a plain Python
program over the decoder's serving loop (flashrt_train.lm.serve) and a pool of simulator processes, each run by the
simulator's own Python on the other side of a pipe.
"""
