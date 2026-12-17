
DEBUG = 0   #  == 11 for extend train

g_block_size = 2000
## Peak triggering parameters
g_channelchoice = -1    # if stereo, pick channel with higher amplitude
g_threshold = 0
g_zeroCrossMax_micro_s = 250   # micro second - maximum time between click zero crossings
g_maxClickWidth_micro_s = 1000 # micro seconds - maximum time between beginning and end of click

## Train classification parameters
g_maxTrainClickGap =2   # if click comes in more that this number of seconds after previous click in train, start a new train
g_minClicksInTrain = 5
g_maxClickGapSecs = 2   # click lists and trains end when next click comes in at least this much later than previous click in list

#classification  buzz, slow, fast based on interclick intervals
g_maxBuzzGapSecs = 0.05    # buzz has delta T less than this 50 ms rate
g_maxFastGapSecs = 0.35    # fast clicks 3 per sec or higher rate
g_maxSlowGapSecs = 1.0     # slow clicks up to this gap length
                           # intervals longer are noted as 'unclassified'

zeroCrossMax_samples = 0  # these will change with different sampling rates
maxClickWidth_samples = 0