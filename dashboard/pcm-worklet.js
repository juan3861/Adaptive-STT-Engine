// Studio-Grade Real-Time AudioWorkletProcessor (16 kHz Anti-Aliased Downsampler)
// Runs on the browser's dedicated audio thread — zero UI-thread drops or stutter.
class PCM16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._acc = [];
    this._accLen = 0;
    this._targetOut = 2048; // 128ms @ 16kHz
    this._ratio = sampleRate / 16000;
    this._phase = 0;
    this._sum = 0;
    this._cnt = 0;
    this._outBuf = new Float32Array(this._targetOut);
    this._outIdx = 0;
    this._peak = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];

    for (let i = 0; i < ch.length; i++) {
      const v = ch[i];
      const av = v < 0 ? -v : v;
      if (av > this._peak) this._peak = av;

      this._sum += v;
      this._cnt += 1;
      this._phase += 1;
      if (this._phase >= this._ratio) {
        this._outBuf[this._outIdx++] = this._sum / this._cnt;
        this._phase -= this._ratio;
        this._sum = 0;
        this._cnt = 0;

        if (this._outIdx >= this._targetOut) {
          const copy = new Float32Array(this._outBuf);
          this.port.postMessage({ pcm: copy, peak: this._peak }, [copy.buffer]);
          this._outIdx = 0;
          this._peak = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('pcm-16k-processor', PCM16kProcessor);
