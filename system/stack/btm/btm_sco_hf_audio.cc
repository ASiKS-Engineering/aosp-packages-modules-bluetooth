/*
 * Copyright 2026 ASiKS Engineering
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * HFP hands-free (HF) audio for SCO over HCI.
 *
 * Android normally expects the HF role to be offloaded: the controller routes
 * SCO to a PCM bus and the audio HAL bridges it to speaker and microphone.
 * Controllers without such a bus (e.g. the Raspberry Pi 5) carry SCO over HCI
 * instead. This file plays the received call audio through AAudio and records
 * the microphone through AAudio, so the normal audio policy picks the devices
 * (e.g. a USB microphone for VOICE_COMMUNICATION).
 *
 * Enabled with bluetooth.hfp.hf.software_datapath.enabled=true.
 *
 * Data flow: btm_route_sco_data() decodes each received SCO packet and calls
 * write() with PCM, then read() for the same amount of PCM to send. SCO is the
 * clock; the ring buffers below absorb the drift to the audio clock.
 */

#define LOG_TAG "sco_hf_audio"

#include <bluetooth/log.h>

#include <cstdint>
#include <cstring>

#include <bluetooth/sysprop.h>
#include "stack/btm/btm_sco.h"
#include "stack/include/btm_api_types.h"

#ifdef __ANDROID__

#include <aaudio/AAudio.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

namespace bluetooth::audio::sco::hf {
namespace {

/* Mono 16-bit PCM ring buffer, single producer and single consumer. */
class PcmRing {
public:
  void reset(size_t capacity_frames) {
    std::lock_guard<std::mutex> lock(mutex_);
    buf_.assign(capacity_frames, 0);
    head_ = 0;
    size_ = 0;
    dropped_ = 0;
  }

  /* Appends samples; drops the oldest ones when full. */
  void push(const int16_t* data, size_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t cap = buf_.size();
    if (cap == 0) return;
    for (size_t i = 0; i < n; i++) {
      if (size_ == cap) {
        head_ = (head_ + 1) % cap;
        size_--;
        dropped_++;
      }
      buf_[(head_ + size_) % cap] = data[i];
      size_++;
    }
  }

  /* Removes up to n samples; returns how many were copied. */
  size_t pop(int16_t* out, size_t n) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t cap = buf_.size();
    const size_t m = std::min(n, size_);
    for (size_t i = 0; i < m; i++) {
      out[i] = buf_[(head_ + i) % cap];
    }
    if (cap) head_ = (head_ + m) % cap;
    size_ -= m;
    return m;
  }

  /* Drops the oldest samples until at most max_frames remain. */
  void trim(size_t max_frames) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (size_ <= max_frames) return;
    const size_t drop = size_ - max_frames;
    head_ = (head_ + drop) % buf_.size();
    size_ -= drop;
    dropped_ += drop;
  }

  size_t size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return size_;
  }

  size_t dropped() {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
  }

private:
  std::mutex mutex_;
  std::vector<int16_t> buf_;
  size_t head_ = 0;
  size_t size_ = 0;
  size_t dropped_ = 0;
};

/* Playback and capture latency targets. */
constexpr int kPrefillMs = 40;     /* buffered before playback/sending starts */
constexpr int kMaxLatencyMs = 160; /* older samples are dropped beyond this */
constexpr int kRingMs = 500;

struct State {
  std::mutex lock; /* guards the streams and sample_rate */
  AAudioStream* out = nullptr;
  AAudioStream* in = nullptr;
  int32_t sample_rate = 0;

  std::atomic<bool> active{false};
  std::atomic<bool> out_primed{false};
  std::atomic<bool> in_primed{false};
  std::atomic<uint32_t> out_underruns{0};
  std::atomic<uint32_t> in_underruns{0};
  std::atomic<uint32_t> generation{0}; /* bumps on every start/stop */

  PcmRing rx; /* SCO -> speaker */
  PcmRing tx; /* microphone -> SCO */
};

State s;

size_t ms_to_frames(int ms) { return static_cast<size_t>(s.sample_rate) * ms / 1000; }

aaudio_data_callback_result_t OutputCallback(AAudioStream* /* stream */, void* /* user */,
                                             void* audio_data, int32_t num_frames) {
  auto* out = static_cast<int16_t*>(audio_data);
  if (!s.out_primed) {
    if (s.rx.size() < ms_to_frames(kPrefillMs)) {
      memset(out, 0, num_frames * sizeof(int16_t));
      return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    s.out_primed = true;
  }
  size_t got = s.rx.pop(out, num_frames);
  if (got < static_cast<size_t>(num_frames)) {
    memset(out + got, 0, (num_frames - got) * sizeof(int16_t));
    s.out_primed = false;
    s.out_underruns++;
  }
  return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

aaudio_data_callback_result_t InputCallback(AAudioStream* /* stream */, void* /* user */,
                                            void* audio_data, int32_t num_frames) {
  s.tx.push(static_cast<const int16_t*>(audio_data), num_frames);
  s.tx.trim(ms_to_frames(kMaxLatencyMs));
  return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

void ErrorCallback(AAudioStream* stream, void* user, aaudio_result_t error);

AAudioStream* OpenStream(aaudio_direction_t direction, int32_t sample_rate) {
  AAudioStreamBuilder* builder = nullptr;
  aaudio_result_t result = AAudio_createStreamBuilder(&builder);
  if (result != AAUDIO_OK) {
    log::error("AAudio_createStreamBuilder failed: {}", AAudio_convertResultToText(result));
    return nullptr;
  }
  AAudioStreamBuilder_setDirection(builder, direction);
  AAudioStreamBuilder_setSampleRate(builder, sample_rate);
  AAudioStreamBuilder_setChannelCount(builder, 1);
  AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
  AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
  AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
  AAudioStreamBuilder_setErrorCallback(builder, ErrorCallback, nullptr);
  if (direction == AAUDIO_DIRECTION_OUTPUT) {
    AAudioStreamBuilder_setUsage(builder, AAUDIO_USAGE_VOICE_COMMUNICATION);
    AAudioStreamBuilder_setContentType(builder, AAUDIO_CONTENT_TYPE_SPEECH);
    AAudioStreamBuilder_setDataCallback(builder, OutputCallback, nullptr);
  } else {
    AAudioStreamBuilder_setInputPreset(builder, AAUDIO_INPUT_PRESET_VOICE_COMMUNICATION);
    AAudioStreamBuilder_setDataCallback(builder, InputCallback, nullptr);
  }

  AAudioStream* stream = nullptr;
  result = AAudioStreamBuilder_openStream(builder, &stream);
  AAudioStreamBuilder_delete(builder);
  if (result != AAUDIO_OK) {
    log::error("Failed to open {} stream at {} Hz: {}",
               direction == AAUDIO_DIRECTION_OUTPUT ? "output" : "input", sample_rate,
               AAudio_convertResultToText(result));
    return nullptr;
  }
  result = AAudioStream_requestStart(stream);
  if (result != AAUDIO_OK) {
    log::error("Failed to start {} stream: {}",
               direction == AAUDIO_DIRECTION_OUTPUT ? "output" : "input",
               AAudio_convertResultToText(result));
    AAudioStream_close(stream);
    return nullptr;
  }
  log::info("{} stream open: rate={} device={} burst={} buffer={}",
            direction == AAUDIO_DIRECTION_OUTPUT ? "output" : "input",
            AAudioStream_getSampleRate(stream), AAudioStream_getDeviceId(stream),
            AAudioStream_getFramesPerBurst(stream), AAudioStream_getBufferSizeInFrames(stream));
  return stream;
}

void CloseStream(AAudioStream*& stream) {
  if (stream == nullptr) return;
  AAudioStream_requestStop(stream);
  AAudioStream_close(stream);
  stream = nullptr;
}

/* Reopens a stream that failed (e.g. its device went away). AAudio does not
 * allow closing a stream from its own callback, so this runs on a thread. */
void ErrorCallback(AAudioStream* stream, void* /* user */, aaudio_result_t error) {
  log::warn("AAudio error {}, reopening stream", AAudio_convertResultToText(error));
  const uint32_t gen = s.generation;
  std::thread([stream, gen]() {
    std::lock_guard<std::mutex> lock(s.lock);
    if (!s.active || s.generation != gen) return;
    if (stream == s.out) {
      CloseStream(s.out);
      s.out_primed = false;
      s.out = OpenStream(AAUDIO_DIRECTION_OUTPUT, s.sample_rate);
    } else if (stream == s.in) {
      CloseStream(s.in);
      s.in_primed = false;
      s.in = OpenStream(AAUDIO_DIRECTION_INPUT, s.sample_rate);
    }
  }).detach();
}

int32_t SampleRateForCodec(tBTM_SCO_CODEC_TYPE codec) {
  switch (codec) {
    case BTM_SCO_CODEC_MSBC:
      return 16000;
    case BTM_SCO_CODEC_LC3:
      return 32000;
    case BTM_SCO_CODEC_CVSD:
    default:
      return 8000;
  }
}

}  // namespace

bool is_enabled() {
  return bluetooth::os::GetSystemPropertyBool("bluetooth.hfp.hf.software_datapath.enabled", false);
}

void start(tBTM_SCO_CODEC_TYPE codec) {
  if (!is_enabled()) return;
  std::lock_guard<std::mutex> lock(s.lock);
  s.generation++;
  CloseStream(s.out);
  CloseStream(s.in);

  s.sample_rate = SampleRateForCodec(codec);
  s.rx.reset(ms_to_frames(kRingMs));
  s.tx.reset(ms_to_frames(kRingMs));
  s.out_primed = false;
  s.in_primed = false;
  s.out_underruns = 0;
  s.in_underruns = 0;
  s.active = true;

  log::info("Starting HF audio, codec={} rate={}", codec, s.sample_rate);
  s.out = OpenStream(AAUDIO_DIRECTION_OUTPUT, s.sample_rate);
  s.in = OpenStream(AAUDIO_DIRECTION_INPUT, s.sample_rate);
}

void stop() {
  std::lock_guard<std::mutex> lock(s.lock);
  if (!s.active) return;
  s.active = false;
  s.generation++;
  CloseStream(s.out);
  CloseStream(s.in);
  log::info("Stopped HF audio: rx dropped={} underruns={}, tx dropped={} underruns={}",
            s.rx.dropped(), s.out_underruns.load(), s.tx.dropped(), s.in_underruns.load());
}

bool is_active() { return s.active; }

size_t write(const uint8_t* buf, uint32_t len) {
  if (!s.active) return 0;
  const size_t frames = len / sizeof(int16_t);
  s.rx.push(reinterpret_cast<const int16_t*>(buf), frames);
  s.rx.trim(ms_to_frames(kMaxLatencyMs));
  return len;
}

size_t read(uint8_t* buf, uint32_t len) {
  if (!s.active) return 0;
  /* Always deliver the full amount: the SCO TX path stops sending when it
   * gets less, so missing microphone data is replaced by silence. */
  const size_t frames = len / sizeof(int16_t);
  auto* out = reinterpret_cast<int16_t*>(buf);
  size_t got = 0;
  if (!s.in_primed && s.tx.size() >= ms_to_frames(kPrefillMs)) {
    s.in_primed = true;
  }
  if (s.in_primed) {
    got = s.tx.pop(out, frames);
    if (got < frames) {
      s.in_primed = false;
      s.in_underruns++;
    }
  }
  memset(out + got, 0, (frames - got) * sizeof(int16_t));
  return frames * sizeof(int16_t);
}

}  // namespace bluetooth::audio::sco::hf

#else  // !__ANDROID__

namespace bluetooth::audio::sco::hf {
bool is_enabled() { return false; }
void start(tBTM_SCO_CODEC_TYPE /* codec */) {}
void stop() {}
bool is_active() { return false; }
size_t read(uint8_t* /* buf */, uint32_t /* len */) { return 0; }
size_t write(const uint8_t* /* buf */, uint32_t /* len */) { return 0; }
}  // namespace bluetooth::audio::sco::hf

#endif  // __ANDROID__
