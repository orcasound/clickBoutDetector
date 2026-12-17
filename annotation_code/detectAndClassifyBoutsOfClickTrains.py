import numpy as np
#import plotly.express as px
import matplotlib.pyplot as plt
import soundfile as sf
import time

from scipy.fft import fft, fftfreq
import math

import os
import pickle
from boutClasses import Click, Train, Bout
#import boutMethodsCopy as boutMethods
import boutMethods
import globals
"""
Here are example user settings:
wavfile = "/home/bigbox/PycharmProjects/clickBoutDetector/clickFile/"   THIS IS SET AROUND line 167
click detection parameters:                                             THESE ARE SET IN globals.py file
globals.g_channelchoice = -1      # if stereo, pick channel with higher amplitude
globals.g_threshold = 7000        # max amplitude is 32k  (Integer samples) abs(wavform peak) must be above this threshold
globals.g_zeroCrossMax_micro_s = 200   # micro seconds  -- don't extend click is zero-crossing is longer than this
globals.g_maxClickWidth_micro_s = 1000 # micro seconds  -- don't extend click if total width is greater than this

bout classification parameters:
globals.g_maxTrainClickGap = 2 * globals.g_maxClickGapSecs # if click comes in more that this number of seconds after previous click in bout, start a new bout
globals.g_minClicksInTrain = 4
globals.g_maxClickGapSecs = 2   # click lists and bouts end when next click comes in at least this much later than previous click in list

Scan wav file in blocks of wav data (globals.g_block_size):
    Detect a click
    Build a list of clicks
    Group clicks when possible into bouts and classify them
    Eliminate clicks that can't be grouped
    Move completed bouts to final bout list

"""

################################################################

#########################################################################################################

def SynchronizeTrainsIntoBout(completed_trains, boutIdx):
    BoutList = []
    timeList = [[obj.time_start, obj.time_end]  for obj in completed_trains]
    groupTimeList = boutMethods.group_intervals(timeList)
    for train in completed_trains:
        tstart = train.time_start
        tend = train.time_end
        for i in range(len(groupTimeList)):
            tgroupStart = groupTimeList[i][0]
            tgroupEnd = groupTimeList[i][1]
            if tstart >= tgroupStart and tend <= tgroupEnd:
                # this i is the group for this train
                if i < len(BoutList):
                    BoutList[i].add_train(train)
                else:
                    BoutList.append(Bout(train, boutIdx))
                    boutIdx += 1
    return BoutList, boutIdx#####################################################################################
#matched, gotEcho, matchedClick, matchedTrain = scanActiveTrainsForMatch(active_trains, this_click)
def scanActiveTrainsForMatch(active_trains, this_click):
    isMatched = False
    gotEcho = False
    matchedTrain = None
    matchedClick = None
    for train in active_trains:
        last_click = train.clicks[-1]
        ICI = this_click.wavSec1 - last_click.wavSec2
        aveLastTwoPks = (np.abs(this_click.peak) + np.abs(last_click.peak)) / 2.0
        deltaPeak = (this_click.peak / last_click.peak)
    ##    print("****************", ICI, this_click.wavSec1, last_click.wavSec2)
        if ICI < 0.01 and deltaPeak < 1:  # echo must have lower amplitude than original click
            matchedClick = last_click
            matchedTrain = train
            train.clicks[-1].gotEcho = True  # Do I want to keep as is redundant with n_echos
            train.n_echos += 1
            gotEcho = True
            isMatched = True
            #break
        if abs(ICI - train.ICI_ave) < 3 * train.ICI_std and deltaPeak > 0.5 and deltaPeak < 1.5:  # these are criteria for EXTENDING a train
            matchedTrain = train
            matchedClick = last_click
            isMatched = True
            #break
        if train.ICI_count == 0 and ICI < globals.g_maxTrainClickGap and deltaPeak > 0.7 and deltaPeak < 1.3:
            matchedTrain = train            # For trains with only one click, put this click in if it isn't too far ahead in time
            matchedClick = last_click
            isMatched = True
            #break
        if matchedTrain == None:
            train.n_skips  += 1


    return isMatched, gotEcho, matchedTrain, matchedClick

def getCompletedTrains(completed_trains, active_trains, thisClick):
    trains2drop = []
    for train in active_trains:
        if thisClick.wavSec1 - train.time_end > globals.g_maxClickGapSecs:
            tryToExtend(train, f, globals.g_threshold * 0.75, +1)
            tryToExtend(train, f, globals.g_threshold * 0.75, -1)
            if train.ICI_count >= globals.g_minClicksInTrain:  # DUMP any trains with less than globals.g_minClicksInTrain or fewer click.
                train.finalizeTrain()
                if train not in completed_trains:
                    completed_trains.append(train)
                else:
                    if globals.DEBUG > 0: print(f"train {train.trainIdx} is in completed_trains")
            trains2drop.append(train)
    for train in trains2drop:
        active_trains.remove(train)

    return completed_trains, active_trains
########################################################################################################
def tryToExtend(train, f, threshold, direction): #  -1 signifies go backwards
    gapAve = train.ICI_ave
    gapStd = train.ICI_std
    currentWavIdx = f.tell()
    if globals.DEBUG == 11 and direction == -1: print("threshold, gapAve, gapStd, currentWavIdx", threshold, gapAve, gapStd, currentWavIdx, "first Train Click", train.clicks[0].idx2, "last train click", train.clicks[-1].idx2, "direction", direction)

    gettingClicks = True
    if direction == 1:  #looking ahead # start from end of last click in train
        priorClick = train.clicks[-1]
        idx = priorClick.idx2
    if direction == -1:
        priorClick = train.clicks[0]  # start from first click in train
        idx = priorClick.idx1 - globals.g_block_size
        if globals.DEBUG == 11: print("idx",idx,"prior idx",priorClick.idx1,globals.g_block_size)
    maxSamples = int((train.ICI_ave + train.ICI_std) * f.samplerate)
    while gettingClicks:
        if globals.DEBUG == 1:
            if direction == -1:
                print("idx, priorClick.idx1", idx, priorClick.idx1)
            if priorClick != None and direction == -1:
                print("136:in tryToExtend wavIdx", idx, "testClick.idx1", idx, priorClick.idx1, direction)
        if idx < 0:
            break
        Done, this_click, n_samples_skipped, idx = boutMethods.getNextClick(-99, f, idx,
                     globals.g_block_size, threshold, maxSamples, direction, priorClick)
        if this_click == None:
            break
        thisGap = abs(this_click.wavSec1 - priorClick.wavSec2)
        err = np.abs(thisGap - gapAve)/gapStd
        if globals.DEBUG == 11 and direction == -1: print("Gap Error", f.tell(),"err", err, "idx", idx, thisGap, gapAve, gapStd, this_click.wavSec1, priorClick.wavSec2, "gapDiff", np.abs(thisGap - gapAve) , "cutoff", gapStd)

        if np.abs(thisGap - gapAve) > gapStd or thisGap > globals.g_maxClickGapSecs:  # stop looking for click if thisGap is not close to gapAve and thisGap is longer than search window
            gettingClicks = False
        else:
            train.add_click_to_train(this_click, direction)
            priorClick = this_click
            if direction == 1:
                idx = this_click.idx2 + 1 # idx just after last click
            if direction == -1:
                if globals.DEBUG == 11:
                    print("Backing up at", this_click.idx1)
                idx = this_click.idx1 - globals.g_block_size - 1  # idx just before first click





########################################################################################################
################################################################  USER PARAMETERS ####################
######################################################################################################

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
wavDir = os.path.join(_REPO_ROOT, "clickFiles") + os.sep

#########################################################################################################

tstart = time.time()
direction = 1

gettingTrain = False

outs = []

N_mat = 25 # len(clicks) - 2 # 10
ICImat = np.zeros([N_mat,N_mat])
ICImatPrior = np.zeros([N_mat,N_mat])
prior_valid_paths = []
tolerance = 0.1
cnt = 0


initial_ICI = 0.1  # or another threshold based on data
# Updated Train Matching Code with Fixed Tolerance at Start
ICI_tolerance = 0.1  # Initial tolerance for matching when ICI_std is not yet calculated


wav_files = [os.path.join(wavDir, file) for file in os.listdir(wavDir) if file.endswith('.wav')]
print("These are the wav files to be processed")
print(wav_files)
if len(wav_files) == 0:
    quit()
wavEnd = wav_files[-1].split("/")[-1]  # grab the last wav file name
boutFile = os.path.join(_REPO_ROOT, "bouts", "bouts_{}_S_threshold_{}.csv".format(wavEnd, globals.g_threshold))

bouts4pickle = []
for wav in wav_files:

    print(f"-------------------- processing wav {wav}")
    f = sf.SoundFile(wav)
    with sf.SoundFile(wav) as f:
        globals.g_samplerate = f.samplerate
    globals.zeroCrossMax_samples = int(globals.g_samplerate * globals.g_zeroCrossMax_micro_s / 1.0e6)  # samples
    globals.maxClickWidth_samples = int(globals.g_samplerate * globals.g_maxClickWidth_micro_s / 1.0e6)  # samples
    globals.g_maxClickGap_samples = int(
        globals.g_samplerate * globals.g_maxClickGapSecs)  # N.B. currently samples is unused but gap secs is used in compress trains
    wavIdx = 0
    clickIdx = 0
    trainIdx = 0
    Done = False
    ##############  train variables
    openTrainList = []  # these are trains that are being formed but are not yet closed
    active_trains = []
    completed_trains = []  # these are completed trains where a train is a group of related trains and are archived
    echoCandidateList = []
    ##############  Click variables
    current_click_list = []
    prior_click_list = []
    priorClick = None
    boutIdx = 0
    with sf.SoundFile(wav) as f:

        globals.g_threshold = boutMethods.setThreshold(0, f, f.samplerate, 1, 7.0)  # do stats on first second and set threshold to mean amp + 5 std devs
        if globals.DEBUG == 0:
            print("threshold for this file starts as", globals.g_threshold)
        priorClick = None

        while not Done:                                         # 0 -> allow search to continue   +number -> stop hunting for click after this many samples
            Done, this_click, n_samples_skipped, wavIdx = boutMethods.getNextClick(clickIdx, f, wavIdx, globals.g_block_size, globals.g_threshold, 0, direction)
            if this_click is None:
                wavIdx += globals.g_block_size  # continue down the file or data stream
            if not Done and this_click != None:
                globals.g_threshold = boutMethods.setThreshold(globals.g_threshold, f, n_samples_skipped, 1.0, 7.0)  # must have at least 1 sec between clicks to update threshold

                clickIdx += 1
                wavIdx = this_click.idx2 + 1   # pick up searching for click just after this one
                priorClick = this_click  # save to pass on to getNextClick to prevent click being detected again when recentering buffer
                if wavIdx > len(f) - globals.g_block_size:
                    Done = True
                    break  # we are done with this wav file
                ### process this_click
                isMatched, gotEcho, matchedTrain, matchedClick = scanActiveTrainsForMatch(active_trains, this_click)
    ##            print("++++++++++++++++++++++++", wavIdx, isMatched, "echo", gotEcho, matchedTrain, matchedClick)
                if gotEcho:
                    echoCandidateList.append([this_click, matchedClick])  # this list is of clicks that likely are followed by an echo of the click
                else:
                    if isMatched:
                        matchedTrain.add_click(this_click, 1) # 1 signifies go forward
                    else: # start a new train
                        newTrain =  Train(trainIdx, this_click, globals.g_threshold, wav,globals.g_maxBuzzGapSecs, globals.g_maxFastGapSecs, globals.g_maxSlowGapSecs)

                        active_trains.append(newTrain)
                        if globals.DEBUG == 1:
                            print("--------------new train at ", wavIdx, wavIdx/f.samplerate, "trainIdx", active_trains[-1].trainIdx)
                        trainIdx += 1
                    completed_trains, active_trains = getCompletedTrains(completed_trains ,active_trains, this_click)
                    if globals.DEBUG == 1:
                        print("len completed_trains", len(completed_trains), "Idxs of completed", [f"{train.trainIdx}" for train in completed_trains])
                        print("active trains:", [f"[{train.trainIdx}, {train.ICI_count}, {train.ICI_ave:0.3f}, {train.peaksHtAve:0.0f}]" for train in active_trains])

                        print("-")

            else:  # we are done with wav file == make sure any active_trains are sent over to completed.
                if len(active_trains) > 0:
                    for train in active_trains:
                        if len(train.clicks) >= globals.g_minClicksInTrain:
                            train.finalizeTrain()
                            if globals.DEBUG == 2 and train.clickClass == "buzz":
                                print("got buzz in train idx", train.trainIdx)
                            if train not in completed_trains:
                                completed_trains.append(train)
                            else:
                                if globals.DEBUG > 0: print(f"train {train.trainIdx} already in completed_trains")

    # done with click detection
    # compress overlapping trains into finalTrains
    if len(completed_trains) > 0:
        boutList, boutIdx = SynchronizeTrainsIntoBout(completed_trains, boutIdx)

        elapsedTime = time.time()-tstart
        print("\nCompleted bout scan of wav file: ", wav)
        print("Total number of bouts is", len(completed_trains),"and scan of wav took {:0.2f} seconds".format(elapsedTime))


        # Save the object to a file
        for bout in boutList:
            bouts4pickle.append(bout)
        csvFile = open(boutFile, 'a')
        header = "Idx,  Nclicks, Nechos, Class, ID,  Start(s), End(s), ave ICI, std ICI, ICI Q, clickFreqsAve, freqs std, clickPeaksAve, peaks std, dataSource\n"
        csvFile.write(header)
        cntr = 1

        '''
                self.time_start = initial_click.wavSec1
                self.time_end = initial_click.wavSec2
                self.clicks = [initial_click]
                self.amplitude_sum = np.int32(initial_click.peak)
                self.amplitude_squared_sum = np.int32(initial_click.peak ** 2)
                self.amplitude_count = 1
                self.ICI_sum = 0
                self.ICI_squared_sum = 0
                self.ICI_count = 0
                self.echo_flag = False
                self.trainClass = None
                # Initial ICI_ave and ICI_std setup
                self.ICI_ave = 0
                self.ICI_std = 0  # Will be updated when enough clicks are present
                self.ICI_tolerance = 0   # N. B. not used, I guess
                self.wavfile

        '''
        for bout in boutList:
            csvFile.write(f"grouped Train: N clicks, {bout.n_clicks}, # bouts ,{len(bout.trainList)}, # echos ,{bout.n_echos}, start ,{bout.time_start:0.3f}, end ,{bout.time_end:0.3f}\n")
            for train in bout.trainList:
                aline = "{},{},{},{},{},{:0.3f},{:0.3f},{:0.4f},{:0.4f},{:0.2f},{},{},{},{},{}\n".\
                    format(cntr, len(train.clicks), train.n_echos, train.clickClass, train.trainIdx, train.time_start, train.time_end, train.ICI_ave, train.ICI_std, train.ICI_Q, train.freqsAve, train.freqsStd, train.peaksHtAve, train.peaksHtStd, train.wavfile)
                csvFile.write(aline)
                cntr += 1
        csvFile.close()

        print(f"Wrote {len(completed_trains)} bouts into a file {boutFile}")

        # Write Audacity label track (one row per train: start<TAB>end<TAB>class)
        wavBasename = os.path.splitext(os.path.basename(wav))[0]
        labelFile = os.path.join(_REPO_ROOT, "bouts", "{}.labels.txt".format(wavBasename))
        labels = []
        for bout in boutList:
            for train in bout.trainList:
                labels.append((train.time_start, train.time_end, train.clickClass))
        labels.sort(key=lambda row: row[0])
        with open(labelFile, 'w') as lf:
            for tstart, tend, label in labels:
                lf.write("{:0.6f}\t{:0.6f}\t{}\n".format(tstart, tend, label))
        print(f"Wrote {len(labels)} Audacity labels into file {labelFile}")
    else:
        print("!!!!!!!!!!!!! NO BOUTS FOUND IN ", wav)

    pickleFile = os.path.join(_REPO_ROOT, "bouts", "bouts_{}__{}.pkl".format(wav_files[0].split("/")[-1] , wav_files[-1].split("/")[-1] ))
    # Check if the file exists and remove it if it does
    if os.path.exists(pickleFile):
        os.remove(pickleFile)
    # Write the new content to the file

    with open(pickleFile, 'ab') as f:
        for bout in bouts4pickle:
   ##         print(bout, bout.boutIdx, "\n", bout.trainList)
            pickle.dump(bout, f)
print("All Done pkl in", pickleFile)