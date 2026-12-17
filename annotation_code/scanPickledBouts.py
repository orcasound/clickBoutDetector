import os
import pickle
from boutClasses import Click, Train, Bout

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
boutDir = os.path.join(_REPO_ROOT, "bouts") + os.sep
pklFile = "bouts_HB_ClicksCopied.wav__HB_ClicksCopied.wav.pkl"


# Load the objects from the file
objects = []
with open(boutDir+pklFile, 'rb') as f:
    while True:
        try:
            obj = pickle.load(f)
            objects.append(obj)
        except EOFError:
            break  # End of file reached


print(objects)
print(f"Number of bouts = {len(objects)}")
'''
        self.ICI_std = 0  # Will be updated when enough clicks are present
        self.ICI_tolerance = 0   # N. B. not used, I guess
        self.ICI_Q = 0
        self.peaksHtAve = 0
        self.peaksHtStd = 0
        self.freqsAve = 0
        self.freqsStd = 0
        self.clickClass = None
        self.maxBuzzGapSecs = maxBuzzGapSecs
        self.maxFastGapSecs = maxFastGapSecs
        self.maxSlowGapSecs = maxSlowGapSecs
        self.wavfile = wavfile
        self.triggerThreshold = threshold
'''
target = "slow_clicks"
target = "buzz"
target = "n_skips"
boutList = []
trainList = []
for bout in objects:
    boutList.append(bout)
    for train in bout.trainList:
        trainList.append(train)
        # if train.clickClass == target or target == "N_skips":
        #     hitList.append([bout, train])

# sort hitList by desired column
# Sort by the second column (index 1) in reverse order
#sorted_items = sorted(hitList, key=lambda x: len(x[1].clicks), reverse=True)
if target != "None":
    sorted_trains = sorted(trainList, key=lambda x: x.peaksHtAve, reverse=True)
if target == "n_skips":
    sorted_trains = sorted(trainList, key=lambda x: x.n_skips/len(x.clicks))

sorted_trains = sorted(trainList, key=lambda x: x.wavfile)

###print(sorted_items)
print(f"target is {target}")
print("train, start,end, skips, clicks, ICI, ICI std dev,  Q,  peakHtAve,  wavfile")
for train in sorted_trains:
    # for click in train.clicks:
    #     if click.clickIdx == -99:
    #         print("Got one", click.savSec1)
    print(
        f"{train.myBout.boutIdx}, {train.time_start:0.3f}, {train.time_end:0.3f}, {train.n_skips}, {len(train.clicks)}, {train.ICI_ave:0.3f}, {train.ICI_std:0.3f}, {train.ICI_Q:0.2f}, {train.peaksHtAve:0.1f}, {train.wavfile.split('/')[-1]}")

