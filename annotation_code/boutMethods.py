import numpy as np
from scipy.signal import find_peaks
import globals
from boutClasses import Click, Train, Bout
from collections import defaultdict

typedict = {}
typedict['FLOAT'] = 'float32'
typedict['PCM_16'] = 'int16'
#########################################
################################# methods
def convertToNumpy(f, typedict, data):  # select channel in wav file and convert data to numpy array
    #  -1 to pick channel with higher amplitude
    global g_channelchoice
    if f.channels == 2:
        if globals.g_channelchoice == -1:
            ch0 = np.average(np.abs(np.frombuffer(data, dtype=typedict[f.subtype])[0::2]))
            ch1 = np.average(np.abs(np.frombuffer(data, dtype=typedict[f.subtype])[1::2]))
            if ch0 > ch1:
                globals.g_channelchoice = 0
            else:
                globals.g_channelchoice = 1
        npdata = np.frombuffer(data, dtype=typedict[f.subtype])[globals.g_channelchoice::2]
    else:
        npdata = np.frombuffer(data, dtype=typedict[f.subtype])
    return npdata

def getNextZero(istart, data, dir):  # dir=1  forward in time  -1 backward
    i = istart
    while (i>0) and (i<len(data)-1) and ((data[i]>0 and data[i+dir]>0) or (data[i]<0 and data[i+dir]<0)) :
###        print(i, data[i], data[i+dir], data[i+2*dir], ((data[i]>0 and data[i+dir]>0) or (data[i]<0 and data[i+dir]<0)))
        i += dir
    i += dir  # just after zero crossing
    if dir>0:
        try:
            maxPk = np.max(np.abs(data[istart:min(i+1, len(data))]))
            if globals.DEBUG == 0: print("in getNextZero", dir, "istart", istart, i, data[i-1:istart], abs(istart - i), "maxPk", maxPk)
        except:
            maxPk = 0
###        print("in getNextZero", dir, "istart", istart, i, data[istart:i + 1], abs(istart - i), "maxPk", maxPk)
    else:
        try:
            maxPk = np.max(np.abs(data[max(0, i-1):istart]))
###            print("in getNextZero", dir, "istart", istart, i, data[i-1:istart], abs(istart - i), "maxPk", maxPk)
        except:
            maxPk = 0
    if (i<=0) or (i>=len(data)):
        return i, 9999, -9999   #signifies that no zero was found in this search
    return i, abs(istart - i), maxPk    # return index of zero  and width to this next zero and max value found in between

def old_constructClick(clickIdx, npdata, phase, wavIdx, direction, wavFile):

    idx = len(npdata)//2 # accumulate post and prior zero crossings starting from click centered in buffer
    crossNext = 0
    crossCnt = 0
    crossTot = []
    lowCnt = 0
    while crossNext <= globals.zeroCrossMax_samples and lowCnt < 4:  # for a good click, the distance between successive zero crossings
                                                             # must be close together though successive peaks may not be as high
                                                             # as the triggering click.
        idx, crossNext, maxNext = getNextZero(idx, npdata, +1)  # look forward in time
        if maxNext < globals.g_threshold:
            lowCnt += 1
        else:
            lowCnt = 0
        if globals.DEBUG == 1: print("+++", idx, idx + wavIdx, crossNext, maxNext, globals.g_threshold, lowCnt)
        if crossNext < globals.zeroCrossMax_samples:
            crossCnt += 1
            crossTot.append(crossNext)
    idx2 = idx        # this is the end of the click
    idx = len(npdata)//2   # reset idx to center (the click peak) of the npdata array
    crossNext = 0
    lowCnt = 0
    while crossNext < globals.zeroCrossMax_samples and lowCnt < 4:
        priorIdx = idx
        idx, crossNext, maxNext = getNextZero(idx, npdata, -1)  # look backward in time
        if globals.DEBUG == 1: print("---", idx, idx + wavIdx, crossNext, maxNext, lowCnt)
        if maxNext < globals.g_threshold:
            lowCnt += 1
        else:
            lowCnt = 0
        if crossNext < globals.zeroCrossMax_samples:
            crossCnt += 1
            crossTot.append(crossNext)
    if len(crossTot) < 4:
        return None  # not enough zero crossings, I guess
    idx1 = max(priorIdx, 0) #this is the beginning of the click
    aveZeroCross = np.mean(crossTot)
    stdZeroCross = np.std(crossTot)
    Q = (stdZeroCross / aveZeroCross) * 100
    if Q < 20:   ### N.B.  NEED TO LOOK AT THIS CUT !!!!!!
        return None
    try:
        clickMax = np.max(np.abs(npdata[idx1:idx2]))
    except:
        clickMax = 0
    # click object peak, freq (sec), width (sec), wavSec1 (sec), wavSec2 (sec), idx1, idx2)
    idx1 += wavIdx  # point click edges to the original wav file indices
    idx2 += wavIdx
    if idx2 <= idx1:
        print("Can't happen")
    return Click(clickIdx, clickMax, phase, globals.g_samplerate/(2*aveZeroCross), (idx2-idx1)/globals.g_samplerate, idx1/globals.g_samplerate, idx2/globals.g_samplerate, idx1, idx2)

def constructClick(imin, imax, npdata, phase, clickIdx, wavIdx, testClick=None):
    idx = imax
    crossWidth = 0
    crossCnt = 0
    crossTot = []
    lowCnt = 0
    while crossWidth <= globals.zeroCrossMax_samples and lowCnt < 4:  # for a good click, the distance between successive zero crossings
                                                             # must be close together though successive peaks may not be as high
                                                             # as the triggering click.
        idx, crossWidth, maxNext = getNextZero(idx, npdata, +1)  # look forward in time
        if maxNext < globals.g_threshold:
            lowCnt += 1
        else:
            lowCnt = 0
        if globals.DEBUG == 1: print("+++", idx, idx + wavIdx, crossWidth, maxNext, globals.g_threshold, lowCnt)
        if crossWidth < globals.zeroCrossMax_samples:
            crossCnt += 1
            crossTot.append(crossWidth)
    idx2 = idx        # this is the end of the click
    idx = imax   # reset idx starting point
    lowCnt = 0
    crossCnt = 0
    crossWidth = 0
    priorIdx = -99
    while crossWidth < globals.zeroCrossMax_samples and lowCnt < 4:
        priorIdx = idx
        idx, crossWidth, maxNext = getNextZero(idx, npdata, -1)  # look backward in time
        if globals.DEBUG == 1: print("---", idx, idx + wavIdx, crossWidth, maxNext, lowCnt)
        if maxNext < globals.g_threshold:
            lowCnt += 1
        else:
            lowCnt = 0
        if crossWidth < globals.zeroCrossMax_samples:
            crossCnt += 1
            crossTot.append(crossWidth)
    if len(crossTot) < 4:
        return None  # not enough zero crossings, I guess
    if priorIdx == -99:
        print("WHY priorIdx == -99")
    idx1 = max(priorIdx, 0) #this is the beginning of the click

    aveZeroCross = np.mean(crossTot)
    stdZeroCross = np.std(crossTot)
    Q = (stdZeroCross / aveZeroCross) * 100
    if Q < 20:   ### N.B.  NEED TO LOOK AT THIS CUT !!!!!!
        return None
    try:
        clickMax = np.max(np.abs(npdata[idx1:idx2]))
    except:
        clickMax = 0
    # click object peak, freq (sec), width (sec), wavSec1 (sec), wavSec2 (sec), idx1, idx2)
    idx1a = idx1 + wavIdx  # point click edges to the original wav file indices
    idx2a = idx2 + wavIdx
    if globals.DEBUG == 10 and testClick != None and testClick.idx1 < idx1a:
        print("in constructClick testClick.idx1 < idx1a Check here", testClick.idx1, idx1a)
    idx1 = idx1a
    idx2 = idx2a
    if idx2 <= idx1:
        print("Can't happen")
    # Click parameters
    #clickIdx, peak, phase, freq, width, wavSec1, wavSec2, idx1, idx2)
    wavSec1 = idx1/globals.g_samplerate
    wavSec2 = idx2/globals.g_samplerate
    return Click(clickIdx, clickMax, phase, globals.g_samplerate/(2*aveZeroCross), (idx2-idx1)/globals.g_samplerate, wavSec1, wavSec2, idx1, idx2)


def setThreshold(priorThreshold, f, npts, minT, nStds):
    if npts/f.samplerate < minT:
        return priorThreshold
    data = f.buffer_read(npts, dtype=typedict[f.subtype])
    npdata = convertToNumpy(f, typedict, data)
    if len(npdata) == 0:
        return priorThreshold
    # Find peaks (local maxima) in amp_data
    peaks, _ = find_peaks(npdata)
    # Get the values at the peaks
    peak_values = npdata[peaks]
    # Calculate mean and standard deviation of the peak values
    mean_peaks = np.mean(peak_values)
    std_peaks = np.max([np.std(peak_values), 1])
    threshold = mean_peaks + nStds*std_peaks
    if priorThreshold > 0:
        threshold = priorThreshold * 0.99 + 0.01 * threshold
    return int(threshold)


def compareICIs(ICI1, ICI2):  # [ ICI, std, tstart, tstop]
    # ICI here is [ICI, sigma, startSec, stopSec]

    if ((ICI1[2] > ICI2[2]) and (ICI1[2] - ICI2[3]) < globals.g_maxClickGapSecs) or \
            ((ICI2[2] > ICI1[2]) and (ICI2[2] - ICI1[3]) < globals.g_maxClickGapSecs) and \
        abs(ICI1[0] - ICI2[0]) < np.mean([ICI1[1], ICI2[1]]):  #  start time of one is greater than the other and start time is not too far ahead and the ICI's are fairly close
            # these two are mergable
        return True
    return False

def CompressTrains(trainList):
    # scan trainList and merge 'similar' ICI bouts together
    ICIlist = [[obj.ICI_ave, obj.ICI_std,obj.peaksHtAve, obj.peaksHtStd, obj.time_start, obj.time_end]  for obj in trainList]

    # build list of bouts that can be combined into a 'complex' bout  e.g. bouts 1, 4, and 5 could be replaced by one complex combo is represented as [ [1, 4, 5], ...]
    complexTrainList = []
    if globals.DEBUG > 0: print("trainList", trainList)
    mergedList = []
    for i in range(len(trainList)-1):
        for j in range(i+1,len(trainList)):
            mergeFlag = compareICIs(ICIlist[i], ICIlist[j])   # [ ICI, std, tstart, tstop]

            if mergeFlag  and j not in mergedList:
                if globals.DEBUG > 0: print("merge bouts: ", mergeFlag, i, j, ICIlist[i], ICIlist[j])
                mergedList.append(j)
                complexTrainList.append([i, j])


    grouped_dict = defaultdict(list)
    # Populate the dictionary
    for key, value in complexTrainList:
        grouped_dict[key].append(value)

    # Convert the dictionary to a list of lists, with each list including the key and its values
    grouped_list = [[key] + values for key, values in grouped_dict.items()]
    if globals.DEBUG > 0: print("grouped_list", grouped_list)
    usedTrains = []
    finalBout = []
    for lst in grouped_list:
        # merge the 'similar' overlapping or close bouts
        thisBout=Bout(trainList[lst[0]])
        usedTrains.append(lst[0])
        for i in range(1, len(lst)):
            thisBout.add_bout(trainList[lst[i]])
            usedTrains.append(lst[i])
        finalBout.append(thisBout)
    usedTrains.sort()
    for i in range(len(trainList)):
        if i not in usedTrains:
            thisBout = Bout(trainList[i])
            finalBout.append(thisBout)
    return finalBout
##########################
def group_intervals(dts):
  """
  Groups a list of [start, stop] time intervals into distinct groups with no overlaps.
  Args:
    dts: A list of [start, stop] time intervals.
  Returns:
    A list of grouped intervals.
  """
  if not dts:
    return []
  dts.sort()  # Sort intervals by start time
  result = [dts[0]]  # Initialize with the first interval
  current_group = result[0]

  for start, stop in dts[1:]:
    if start <= current_group[1]:  # Overlap detected
      current_group[1] = max(current_group[1], stop)  # Extend the current group
    else:
      current_group = [start, stop]  # Start a new group
      result.append(current_group)
  return result
#########################
def find_first_above_threshold(values, threshold, maxClickHalfWidth, flag):
    if flag == 1:  # Search from the beginning
        for index, value in enumerate(values):
            if value > threshold:
                i1 = np.max([0, index-maxClickHalfWidth])
                i2 = np.min([index+maxClickHalfWidth, len(values)-1])
                clickValues = values[i1:i2]
                imax = np.argmax(clickValues)
                imin = np.argmin(clickValues)
                value = np.max([abs(clickValues[imin]), clickValues[imax]])

                return imax + i1, imin + i1, value
    elif flag == -1:  # Search from the end
        for index in range(len(values) - 1, -1, -1):
            if values[index] > threshold:
                i1 = np.max([0, index-maxClickHalfWidth])
                i2 = np.min([index+maxClickHalfWidth, len(values)-1])
                clickValues = values[i1:i2]
                imax = np.argmax(clickValues)
                imin = np.argmin(clickValues)
                value = np.max([abs(clickValues[imin]), clickValues[imax]])
                return imax + i1, imin + i1, value

    return None, None, None  # Return None if no value exceeds the threshold

def getNextClick(clickIdx, f, wavIdx, block_size, threshold, maxIdxJump, direction, testClick = None):
    originalBlock_size = block_size
    wavIdx_initial = wavIdx
    npdata = np.zeros(5)  # just a place holder
    gotClick = False
    phase = 0   #  +1 it highest peak in click is +, -1 it highest peak is -
    if  wavIdx > f.frames - block_size:  # Don't try to read beyond the file
        if globals.DEBUG > 0:
            print("getNextClick reading off end ", f.tell(), wavIdx, len(f))
        return True, None, wavIdx - wavIdx_initial, wavIdx
    if direction == 1:
        f.seek(wavIdx)
    if direction == -1:
        f.seek(wavIdx -  block_size)  # wavIdx is pointing to BEGINNING of the current block_size
    maxClickWidth_samples = globals.g_maxClickWidth_micro_s * globals.g_samplerate / 1e6
    val = None
    while not gotClick:
        block_size = originalBlock_size
        if direction == 1 and wavIdx + block_size > len(f):
            block_size = len(f) - wavIdx  # adjust block_size nearing end of wav file
###                print("g_blocksize is", g_block_size, "wavIdx", wavIdx, "len(f)", len(f))
            if block_size == 0:
                return True, None, wavIdx - wavIdx_initial, wavIdx  # True here says we have reached the end of the wav file
        data = f.buffer_read(block_size, dtype=typedict[f.subtype])
        npdata = convertToNumpy(f, typedict, data)
        if globals.DEBUG == 11 and direction == -1:
            print("in getNextClick  waveIdx", wavIdx, "tell", f.tell(), "Max val", npdata[np.argmax(npdata)])
        if npdata[np.argmax(npdata)] > threshold:
            imax, imin, val = find_first_above_threshold(npdata, threshold, int(maxClickWidth_samples//2), direction)
            # imax is index of first maximum, imin is first minimum in this databuffer
            if globals.DEBUG == 0 and val != None:
                print("----- in getNextClick at f.tell()", f.tell(), "wavIdx", wavIdx, "Max is", val, "at", imax, "thresh", threshold, "direction", direction)

            if val != None and val >= threshold:
    ##             print("found peak in buffer above threshold, file pointer", f.tell(), "wavIdx", wavIdx, val, threshold)
                if npdata[imax] > np.abs(npdata[imin]):
                    phase = +1   # Highest peak in click sets the 'phase'
                else:
                    phase = -1
                gotClick = True
                break

        if globals.DEBUG == 0 and val != None: print("in getNextCick_ 2 wavIdx is", wavIdx, "peak val", val, "threshold", threshold)

        if (maxIdxJump > 0 and np.abs(wavIdx - wavIdx_initial) > maxIdxJump):  # N.B. check this wavIdx < block_size ???
            return False, None, wavIdx - wavIdx_initial, wavIdx   # no click available   #  have gone past beginning of file  --  return None

        if not gotClick and wavIdx  < f.frames - block_size - 10:
            if direction == 1:
                wavIdx += len(npdata) + 10  # step to just beyond this buffer
            else:
                if wavIdx < 2 * (len(npdata) + 10):
                    return False, None, wavIdx - wavIdx_initial, wavIdx  # no click available
                wavIdx -=  2 * (len(npdata) + 10) # step back TWO buffer lengths

            f.seek(wavIdx)
        else:
            return False, None, wavIdx - wavIdx_initial, wavIdx  # no click available
    if len(npdata) < 10:   # N.B. isn't this always equal g_block_size
            return False, None, wavIdx - wavIdx_initial, wavIdx   # no click available
        # we have at least one peak in this npdata buffer
    wavFile = f.name
#    nextClick = old_constructClick(clickIdx, npdata, phase, wavIdx, wavFile, direction)
#     if direction == -1:
#         if wavIdx < testClick.idx1:
#             print("Wow....",wavIdx, "<", testClick.idx1)
    nextClick = constructClick(imin, imax, npdata, phase, clickIdx, wavIdx, testClick)

    if nextClick != None: wavIdx = nextClick.idx2 + 20
    return False, nextClick, wavIdx - wavIdx_initial, wavIdx  # False means not at end of wav file  len(f) is final locaition in wav file

