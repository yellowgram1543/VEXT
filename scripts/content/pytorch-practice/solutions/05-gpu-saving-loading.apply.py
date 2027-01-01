# The outputs that the notebook prints. The solutions of the milestones are in ../c3_5_gpu.py
output_1 = """
403 million weights
needed without any data: 6.4 GB
per example: 0.98 MB
largest batch on a card with 16 GB: about 9700
"""

output_2 = """
monday: all quiet, saved up to step 100
tuesday: all quiet, saved up to step 200
wednesday: power failure while saving, saved up to step 200
thursday: disk error, saved up to step 200
"""

output_3 = """
two power failures, 6 epochs, and not a single number is different
loss of the last epoch: 0.33
right on validation photos: 85%
"""
