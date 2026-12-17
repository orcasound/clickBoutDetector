import numpy as np

################################# classes
class Click():
    def __init__(self, clickIdx, peak, phase, freq, width, wavSec1, wavSec2, idx1, idx2):
        self.clickIdx = clickIdx
        self.peak = np.int64(peak)
        self.phase = phase   # +1 if maximum amp occurs before minimum amp, -1 otherwise
        self.freq = freq
        self.width = width   # width and other values along time axis are in seconds
        self.wavSec1 = wavSec1
        self.wavSec2 = wavSec2
        self.idx1 = np.int32(idx1)
        self.idx2 = np.int32(idx2)
        self.gotEcho = False

class Train:
    def __init__(self, trainIdx, initial_click, threshold, wavfile, maxBuzzGapSecs, maxFastGapSecs, maxSlowGapSecs):
        self.myBout = None   # pointer back to parent
        self.trainIdx = trainIdx
        self._time_start = initial_click.wavSec1   #  _ indicates this is a 'setter' for DEBUGGING purposes
        self._time_end = initial_click.wavSec2
        self.clicks = [initial_click]
        self.n_echos  = 0
        if initial_click.gotEcho:
            self.n_echos += 1
        self.amplitude_sum = np.int32(initial_click.peak)
        self.amplitude_squared_sum = np.int32(initial_click.peak ** 2)
        self.amplitude_count = 1
        self.ICI_sum = 0
        self.ICI_squared_sum = 0
        self.ICI_count = 0
        self.echo_flag = False
        # Initial ICI_ave and ICI_std setup
        self.ICI_ave = 0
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
        self.n_skips = 0    # a train complexity parameter: in scanActiveTrainsForMatch, this gets incremented whenever
                            # a new click does not match the most recent click in this train in active_trains

    @property
    def time_start(self):
        return self._time_start
    @time_start.setter
    def time_start(self, value):
        #print(self, "----start-------", self.time_start, self.time_end, value)
        self._time_start = value

    @property
    def time_end(self):
        return self._time_end
    @time_end.setter
    def time_end(self, value):
        #print(self, "----end-------", self.time_start, self.time_end, value)
        self._time_end = value

    def add_click(self, click, direction):
        previous_click = self.clicks[-1]
        ICI = click.wavSec1 - previous_click.wavSec2

        if self.ICI_count == 0:
            self.add_click_to_train(click, direction)
        else:
            # Use standard ICI_ave and ICI_std once available
            if abs(ICI - self.ICI_ave) <= 2 * self.ICI_std:
                self.add_click_to_train(click, direction)
            else:
                self.remove_outliers()

    def add_click_to_train(self, click, direction):
        # Add the click and update bout properties
        if direction  == 1:
            self.time_end = click.wavSec2
            self.clicks.append(click)
        if direction == -1:
            self.time_start = click.wavSec1
            self.clicks.insert(0, click)
        if click.gotEcho:
            self.n_echos += 1
        # Update amplitude statistics
        self.amplitude_sum += np.abs(click.peak)
        self.amplitude_squared_sum += click.peak ** 2
        self.amplitude_count += 1
        self.avg_amplitude = self.amplitude_sum / self.amplitude_count
        if direction == 1:
            gap = self.clicks[-1].wavSec1 - self.clicks[-2].wavSec2
        if direction == -1:
            gap = self.clicks[1].wavSec1 - self.clicks[0].wavSec2
        # Update ICI statistics
        self.ICI_sum += gap
        self.ICI_squared_sum += gap ** 2
        self.ICI_count += 1
        self.ICI_ave = self.ICI_sum / self.ICI_count
        if self.ICI_std == 0:
            self.ICI_std = 0.25 * self.ICI_ave  # N.B. guess this when we only have two clicks in bout so far
        # Only update ICI_ave and ICI_std once we have enough data
        if self.ICI_count > 1:
            self.ICI_ave = self.ICI_sum / self.ICI_count
            self.ICI_std = np.max([0.25*self.ICI_ave, ((self.ICI_squared_sum / self.ICI_count) - (self.ICI_ave ** 2)) ** 0.5])

    def remove_outliers(self):
        valid_clicks = [self.clicks[0]]
        for i in range(1, len(self.clicks)):
            gap = self.clicks[i].wavSec1 - self.clicks[i-1].wavSec2
            if abs(gap - self.ICI_ave) <= 2 * self.ICI_std:
                valid_clicks.append(self.clicks[i])

        self.clicks = valid_clicks
        self._recalculate_stats()

    def _recalculate_stats(self):
        self.ICI_sum = 0
        self.ICI_squared_sum = 0
        self.ICI_count = 0
        for i in range(1, len(self.clicks)):
            gap = self.clicks[i].wavSec1 - self.clicks[i-1].wavSec2
            self.ICI_sum += gap
            self.ICI_squared_sum += gap ** 2
            self.ICI_count += 1
        if self.ICI_count > 0:
            self.ICI_ave = self.ICI_sum / self.ICI_count
            self.ICI_std = np.max([0.25*self.ICI_ave, ((self.ICI_squared_sum / self.ICI_count) - (self.ICI_ave ** 2)) ** 0.5])

    def finalizeTrain(self):  # do some checking etc here
        # Using list comprehension
        peaks = [obj.peak for obj in self.clicks]
        self.peaksHtAve = int(np.mean(peaks))
        self.peaksHtStd = int(np.std(peaks))
        freqs = [obj.freq for obj in self.clicks]
        self.freqsAve = int(np.mean(freqs))
        self.freqsStd = int(np.std(freqs))

        # set bout class  Buzz, Slow Click, Fast Click  Need to somehow add ICI decreasing
        if self.ICI_ave < self.maxBuzzGapSecs:
            self.clickClass = 'buzz'
        else:
            if self.ICI_ave < self.maxFastGapSecs:
                self.clickClass = 'fast_clicks'
            else:
                if self.ICI_ave < self.maxSlowGapSecs:
                    self.clickClass = 'slow_clicks'
                else:
                    self.clickClass = 'very_slow_clicks'
        self.ICI_Q = self.ICI_ave/self.ICI_std

        return

class Bout():
    def __init__(self, train, boutIdx):
        self.time_start = train.time_start
        self.time_end = train.time_end
        self.trainList = [train]
        train.myBout = self  # keep a pointer to parent
        self.n_clicks = len(train.clicks)
        self.n_trains = 1
        self.n_echos = train.n_echos
        self.boutIdx = boutIdx
    def add_train(self, train):
        train.myBout = self  # keep a pointer to parent
        if train.time_start < self.time_start:
            self.time_start = train.time_start
        if train.time_end > self.time_end:
            self.time_end = train.time_end
        self.trainList.append(train)
        self.n_clicks += len(train.clicks)
        self.n_trains += 1
        self.n_echos += train.n_echos

