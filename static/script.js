(function () {
    "use strict";

    function registerServiceWorker() {
        if ("serviceWorker" in navigator) {
            navigator.serviceWorker.register("/sw.js").catch(function () {
                return null;
            });
        }
    }

    function animateCounters() {
        var counters = document.querySelectorAll("[data-counter]");
        counters.forEach(function (counter) {
            var target = Number(counter.getAttribute("data-counter") || 0);
            var current = 0;
            var step = Math.max(1, Math.ceil(target / 28));
            var timer = setInterval(function () {
                current += step;
                if (current >= target) {
                    current = target;
                    clearInterval(timer);
                }
                counter.textContent = String(current);
            }, 30);
        });
    }

    function clamp(value, min, max) {
        return Math.max(min, Math.min(max, value));
    }

    function initAssessmentPage() {
        var form = document.getElementById("assessmentForm");
        if (!form) {
            animateCounters();
            return;
        }

        var startRecordingBtn = document.getElementById("start_recording");
        var stopRecordingBtn = document.getElementById("stop_recording");
        var audioInput = document.getElementById("audio_file");
        var audioPreview = document.getElementById("audio_preview");
        var recordStatus = document.getElementById("record_status");
        var audioMeter = document.getElementById("audio_meter");

        var video = document.getElementById("video");
        var captureCanvas = document.getElementById("capture_canvas");
        var captureFaceBtn = document.getElementById("capture_face");
        var faceStatus = document.getElementById("face_status");
        var facePreview = document.getElementById("face_preview");
        var faceSnapshotInput = document.getElementById("face_snapshot");
        var faceMetricsInput = document.getElementById("face_metrics");

        var memoryWordsNode = document.getElementById("memory_words");
        var memoryInput = document.getElementById("memory_input");
        var memoryStatus = document.getElementById("memory_status");
        var startMemoryBtn = document.getElementById("start_memory");

        var startReactionBtn = document.getElementById("start_reaction");
        var reactionTarget = document.getElementById("reaction_target");
        var reactionResult = document.getElementById("reaction_result");

        var startPatternBtn = document.getElementById("start_pattern");
        var patternSequenceNode = document.getElementById("pattern_sequence");
        var patternInput = document.getElementById("pattern_input");
        var patternStatus = document.getElementById("pattern_status");

        var textInput = document.getElementById("text_input");
        var formStatus = document.getElementById("form_status");
        var qaPayloadInput = document.getElementById("qa_payload");
        var memoryScoreInput = document.getElementById("memory_score");
        var reactionTimeInput = document.getElementById("reaction_time");
        var patternScoreInput = document.getElementById("pattern_score");

        var assistantBtn = document.getElementById("assistant_btn");
        var connectionStatus = document.getElementById("connection_status");

        var state = {
            recording: false,
            audioChunks: [],
            audioContext: null,
            processor: null,
            sourceNode: null,
            micStream: null,
            meterFrames: [],
            faceStream: null,
            prevGrayFrame: null,
            frameDiffs: [],
            memoryWords: (memoryWordsNode.dataset.words || "").split(",").map(function (w) {
                return w.trim().toLowerCase();
            }).filter(Boolean),
            reactionArmed: false,
            reactionStartMs: 0,
            reactionMs: 0,
            reactionTimerId: null,
            patternSequence: "",
        };

        function updateConnectionStatus() {
            if (navigator.onLine) {
                connectionStatus.textContent = "Online sync ready";
                connectionStatus.style.borderColor = "rgba(68, 207, 130, 0.45)";
            } else {
                connectionStatus.textContent = "Offline mode active";
                connectionStatus.style.borderColor = "rgba(243, 195, 71, 0.45)";
            }
        }

        function speak(message) {
            if (!("speechSynthesis" in window)) {
                formStatus.textContent = "Voice assistant is not supported in this browser.";
                return;
            }
            window.speechSynthesis.cancel();
            var utterance = new SpeechSynthesisUtterance(message);
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            window.speechSynthesis.speak(utterance);
        }

        function getRms(buffer) {
            var sumSquares = 0;
            for (var i = 0; i < buffer.length; i += 1) {
                sumSquares += buffer[i] * buffer[i];
            }
            return Math.sqrt(sumSquares / Math.max(buffer.length, 1));
        }

        function mergeBuffers(buffers) {
            var totalLength = buffers.reduce(function (acc, current) {
                return acc + current.length;
            }, 0);

            var merged = new Float32Array(totalLength);
            var offset = 0;
            buffers.forEach(function (buffer) {
                merged.set(buffer, offset);
                offset += buffer.length;
            });
            return merged;
        }

        function writeString(view, offset, value) {
            for (var i = 0; i < value.length; i += 1) {
                view.setUint8(offset + i, value.charCodeAt(i));
            }
        }

        function floatTo16BitPCM(view, offset, input) {
            for (var i = 0; i < input.length; i += 1, offset += 2) {
                var sample = Math.max(-1, Math.min(1, input[i]));
                view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
            }
        }

        function encodeWav(samples, sampleRate) {
            var buffer = new ArrayBuffer(44 + samples.length * 2);
            var view = new DataView(buffer);

            writeString(view, 0, "RIFF");
            view.setUint32(4, 36 + samples.length * 2, true);
            writeString(view, 8, "WAVE");
            writeString(view, 12, "fmt ");
            view.setUint32(16, 16, true);
            view.setUint16(20, 1, true);
            view.setUint16(22, 1, true);
            view.setUint32(24, sampleRate, true);
            view.setUint32(28, sampleRate * 2, true);
            view.setUint16(32, 2, true);
            view.setUint16(34, 16, true);
            writeString(view, 36, "data");
            view.setUint32(40, samples.length * 2, true);
            floatTo16BitPCM(view, 44, samples);

            return new Blob([view], { type: "audio/wav" });
        }

        function stopMicTracks() {
            if (state.micStream) {
                state.micStream.getTracks().forEach(function (track) {
                    track.stop();
                });
            }
        }

        function finalizeRecording() {
            if (!state.audioChunks.length) {
                recordStatus.textContent = "No audio captured. Try again.";
                return;
            }

            var merged = mergeBuffers(state.audioChunks);
            var wavBlob = encodeWav(merged, 44100);
            var file = new File([wavBlob], "voice_sample.wav", { type: "audio/wav" });
            var transfer = new DataTransfer();
            transfer.items.add(file);
            audioInput.files = transfer.files;

            audioPreview.src = URL.createObjectURL(wavBlob);
            audioPreview.hidden = false;
            recordStatus.textContent = "Voice captured and ready for backend analysis.";
            audioMeter.style.setProperty("--meter-width", "100%");
            setTimeout(function () {
                audioMeter.style.setProperty("--meter-width", "0%");
            }, 400);
        }

        function stopRecording() {
            if (!state.recording) {
                return;
            }

            state.recording = false;
            stopRecordingBtn.disabled = true;
            startRecordingBtn.disabled = false;
            recordStatus.textContent = "Finalizing audio...";

            if (state.processor) {
                state.processor.disconnect();
            }
            if (state.sourceNode) {
                state.sourceNode.disconnect();
            }
            if (state.audioContext) {
                state.audioContext.close();
            }

            stopMicTracks();
            finalizeRecording();
        }

        function startRecording() {
            if (state.recording) {
                return;
            }

            state.audioChunks = [];
            navigator.mediaDevices.getUserMedia({ audio: true }).then(function (stream) {
                state.recording = true;
                state.micStream = stream;
                state.audioContext = new (window.AudioContext || window.webkitAudioContext)();
                state.sourceNode = state.audioContext.createMediaStreamSource(stream);
                state.processor = state.audioContext.createScriptProcessor(4096, 1, 1);

                state.processor.onaudioprocess = function (event) {
                    if (!state.recording) {
                        return;
                    }
                    var channelData = event.inputBuffer.getChannelData(0);
                    state.audioChunks.push(new Float32Array(channelData));
                    var rms = getRms(channelData);
                    var width = clamp(Math.round(rms * 280), 3, 100);
                    audioMeter.style.setProperty("--meter-width", width + "%");
                };

                state.sourceNode.connect(state.processor);
                state.processor.connect(state.audioContext.destination);

                startRecordingBtn.disabled = true;
                stopRecordingBtn.disabled = false;
                recordStatus.textContent = "Recording in progress (auto stop at 6 sec)...";

                setTimeout(function () {
                    if (state.recording) {
                        stopRecording();
                    }
                }, 6000);
            }).catch(function () {
                recordStatus.textContent = "Microphone permission denied. Please allow access and retry.";
            });
        }

        function createGrayFrame(imageData) {
            var gray = new Uint8ClampedArray(imageData.width * imageData.height);
            for (var i = 0, j = 0; i < imageData.data.length; i += 4, j += 1) {
                gray[j] = (0.299 * imageData.data[i]) + (0.587 * imageData.data[i + 1]) + (0.114 * imageData.data[i + 2]);
            }
            return gray;
        }

        function averageDifference(a, b) {
            if (!a || !b || a.length !== b.length) {
                return 0;
            }
            var total = 0;
            for (var i = 0; i < a.length; i += 1) {
                total += Math.abs(a[i] - b[i]);
            }
            return total / a.length;
        }

        function computeFaceMetrics() {
            if (!state.frameDiffs.length) {
                return {
                    movement_avg: 0,
                    expression_variability: 0,
                    sample_count: 0,
                };
            }

            var mean = state.frameDiffs.reduce(function (acc, current) {
                return acc + current;
            }, 0) / state.frameDiffs.length;

            var variance = state.frameDiffs.reduce(function (acc, current) {
                var delta = current - mean;
                return acc + (delta * delta);
            }, 0) / state.frameDiffs.length;

            var std = Math.sqrt(variance);
            return {
                movement_avg: Number(mean.toFixed(2)),
                expression_variability: Number(clamp(std / 45, 0, 1).toFixed(3)),
                sample_count: state.frameDiffs.length,
            };
        }

        function monitorFaceFrames() {
            var probeCanvas = document.createElement("canvas");
            probeCanvas.width = 160;
            probeCanvas.height = 120;
            var probeContext = probeCanvas.getContext("2d", { willReadFrequently: true });

            setInterval(function () {
                if (!video || video.readyState < 2) {
                    return;
                }
                probeContext.drawImage(video, 0, 0, probeCanvas.width, probeCanvas.height);
                var frame = probeContext.getImageData(0, 0, probeCanvas.width, probeCanvas.height);
                var grayFrame = createGrayFrame(frame);

                if (state.prevGrayFrame) {
                    var diff = averageDifference(grayFrame, state.prevGrayFrame);
                    state.frameDiffs.push(diff);
                    if (state.frameDiffs.length > 140) {
                        state.frameDiffs.shift();
                    }
                }

                state.prevGrayFrame = grayFrame;
            }, 350);
        }

        function initCamera() {
            navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 640, height: 360 } })
                .then(function (stream) {
                    state.faceStream = stream;
                    video.srcObject = stream;
                    faceStatus.textContent = "Camera live. Capture once your face is centered.";
                    monitorFaceFrames();
                })
                .catch(function () {
                    faceStatus.textContent = "Camera access denied. Facial module may be limited.";
                });
        }

        function captureFace() {
            if (!video || video.readyState < 2) {
                faceStatus.textContent = "Camera not ready yet.";
                return;
            }

            captureCanvas.width = video.videoWidth || 640;
            captureCanvas.height = video.videoHeight || 360;
            var context = captureCanvas.getContext("2d");
            context.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

            var dataUrl = captureCanvas.toDataURL("image/jpeg", 0.9);
            faceSnapshotInput.value = dataUrl;

            facePreview.src = dataUrl;
            facePreview.hidden = false;

            var metrics = computeFaceMetrics();
            faceMetricsInput.value = JSON.stringify(metrics);
            faceStatus.textContent = "Face captured. Movement score: " + metrics.movement_avg;
        }

        function startMemoryRound() {
            startMemoryBtn.disabled = true;
            var seconds = 8;
            var words = state.memoryWords.map(function (word) {
                return word.charAt(0).toUpperCase() + word.slice(1);
            }).join(" | ");

            memoryWordsNode.textContent = words;
            memoryStatus.textContent = "Memorize now. Hiding in " + seconds + "s";

            var countdown = setInterval(function () {
                seconds -= 1;
                if (seconds > 0) {
                    memoryStatus.textContent = "Memorize now. Hiding in " + seconds + "s";
                    return;
                }
                clearInterval(countdown);
                memoryWordsNode.textContent = "Words hidden. Enter what you remember.";
                memoryStatus.textContent = "Type recalled words in any order.";
                startMemoryBtn.disabled = false;
            }, 1000);
        }

        function scoreMemory() {
            var typed = (memoryInput.value || "").toLowerCase().split(/[^a-z]+/).filter(Boolean);
            var unique = new Set(typed);
            var score = 0;
            state.memoryWords.forEach(function (word) {
                if (unique.has(word)) {
                    score += 1;
                }
            });
            return score;
        }

        function resetReactionTarget() {
            state.reactionArmed = false;
            reactionTarget.textContent = "WAIT";
            reactionTarget.classList.remove("ready");
            reactionTarget.classList.add("waiting");
        }

        function startReactionTest() {
            if (state.reactionTimerId) {
                clearTimeout(state.reactionTimerId);
                state.reactionTimerId = null;
            }

            state.reactionMs = 0;
            reactionResult.textContent = "Get ready...";
            resetReactionTarget();

            var delay = Math.floor(1200 + Math.random() * 2300);
            state.reactionTimerId = setTimeout(function () {
                reactionTarget.classList.remove("waiting");
                reactionTarget.classList.add("ready");
                reactionTarget.textContent = "CLICK";
                state.reactionArmed = true;
                state.reactionStartMs = performance.now();
            }, delay);
        }

        function handleReactionClick() {
            if (!state.reactionArmed) {
                reactionResult.textContent = "Too early. Wait for green.";
                return;
            }

            state.reactionArmed = false;
            state.reactionMs = performance.now() - state.reactionStartMs;
            reactionResult.textContent = "Reaction time: " + Math.round(state.reactionMs) + " ms";
            reactionTarget.classList.remove("ready", "waiting");
            reactionTarget.textContent = "DONE";
        }

        function generatePattern() {
            var length = 4;
            var sequence = "";
            for (var i = 0; i < length; i += 1) {
                sequence += String(Math.floor(Math.random() * 9) + 1);
            }

            state.patternSequence = sequence;
            patternSequenceNode.textContent = sequence;
            patternStatus.textContent = "Memorize quickly...";

            setTimeout(function () {
                patternSequenceNode.textContent = "* * * *";
                patternStatus.textContent = "Type the same sequence.";
            }, 3300);
        }

        function scorePattern() {
            var entered = (patternInput.value || "").trim();
            if (!state.patternSequence) {
                return 0;
            }
            var score = 0;
            for (var i = 0; i < state.patternSequence.length; i += 1) {
                if (entered[i] && entered[i] === state.patternSequence[i]) {
                    score += 1;
                }
            }
            return score;
        }

        function buildQaPayload() {
            return {
                forgetfulness: Number(document.getElementById("q_forgetfulness").value || 0),
                confusion: Number(document.getElementById("q_confusion").value || 0),
                sleep_change: Number(document.getElementById("q_sleep").value || 0),
                mood_change: Number(document.getElementById("q_mood").value || 0),
            };
        }

        function localFallbackRisk(memoryScore, patternScore, reactionMsValue) {
            var textLength = (textInput.value || "").trim().split(/\s+/).filter(Boolean).length;
            var score = 0;
            score += clamp(5 - memoryScore, 0, 5) * 12;
            score += clamp(4 - patternScore, 0, 4) * 8;
            score += reactionMsValue > 0 ? clamp((reactionMsValue - 320) / 25, 0, 30) : 12;
            score += clamp(12 - textLength, 0, 12) * 1.2;
            if (!faceSnapshotInput.value) {
                score += 8;
            }
            return Math.round(clamp(score, 0, 100));
        }

        function validateAndPrepareSubmission(event) {
            var memoryScore = scoreMemory();
            var patternScore = scorePattern();
            var reactionMsValue = Math.round(state.reactionMs || 0);

            memoryScoreInput.value = String(memoryScore);
            patternScoreInput.value = String(patternScore);
            reactionTimeInput.value = String(reactionMsValue);
            qaPayloadInput.value = JSON.stringify(buildQaPayload());
            faceMetricsInput.value = JSON.stringify(computeFaceMetrics());

            var words = (textInput.value || "").trim().split(/\s+/).filter(Boolean);
            if (words.length < 6) {
                event.preventDefault();
                formStatus.textContent = "Please enter a longer text response (at least 6 words).";
                return;
            }

            if (!audioInput.files.length) {
                event.preventDefault();
                formStatus.textContent = "Record voice sample before submitting.";
                return;
            }

            if (!faceSnapshotInput.value) {
                captureFace();
            }

            if (!navigator.onLine) {
                event.preventDefault();
                var fallback = localFallbackRisk(memoryScore, patternScore, reactionMsValue);
                formStatus.textContent = "Offline fallback score: " + fallback + "/100. Reconnect to upload full AI report.";
                return;
            }

            formStatus.textContent = "Submitting and generating Gemini multimodal diagnosis...";
        }

        startRecordingBtn.addEventListener("click", startRecording);
        stopRecordingBtn.addEventListener("click", stopRecording);
        captureFaceBtn.addEventListener("click", captureFace);

        startMemoryBtn.addEventListener("click", startMemoryRound);
        startReactionBtn.addEventListener("click", startReactionTest);
        reactionTarget.addEventListener("click", handleReactionClick);
        startPatternBtn.addEventListener("click", generatePattern);

        assistantBtn.addEventListener("click", function () {
            speak("Welcome to Cogniscan. Step one: record your voice. Step two: capture your face. Step three: answer questions and complete all mini games. Then submit for your Gemini multimodal diagnosis report.");
        });

        form.addEventListener("submit", validateAndPrepareSubmission);

        window.addEventListener("online", updateConnectionStatus);
        window.addEventListener("offline", updateConnectionStatus);

        updateConnectionStatus();
        resetReactionTarget();
        initCamera();
    }

    registerServiceWorker();
    initAssessmentPage();
}());
