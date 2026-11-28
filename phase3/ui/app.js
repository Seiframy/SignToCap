import {beginEvidence,evidenceEvent,frameMetric,startRecording,stopRecording,finishEvidence,updateCost} from "./evidence.js";
const $ = id => document.getElementById(id);
const owner = crypto.randomUUID();
let catalog = {}, position = 0, duration = 0, deadlineTimer, finishing = false;
const ui = Object.fromEntries(["mode","mode-label","track","track-label","preview","start","stop","commit","copy",
  "status","video","empty","empty-title","empty-text","partial","finals","no-finals"].map(id => [id, $(id)]));
let capabilities, tracks, stream, active = false, busy = false, pending = null, timer, epoch = 0, beginning;
let partial = "", stable = "", draftSegment, finals = [], lastSlot = -1, pollTimer;
const frameQueue = [];
const maxQueuedFrames = 6;
let captureFps = 3, batchSize = 1, sentenceLimit = 0, sentenceClosed = false;
let sentenceFrames = 0, sentenceGap = false, sentenceBatchTimer;
let captureBase = null, uploadUrl;
let frameCallback, commitCutoff, bufferDrops = 0, lastPresentedFrame = -1;
let gpuRequest = false, gpuError = "", currentOptions = "", refreshingGPU;
let discoveringGPU = false, discoveryError = "";
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

const live = () => ui.mode.value === "live";
const sentence = () => ui.mode.value === "sentence";
const continuous = () => ui.mode.value === "continuous";
const camera = () => live() || sentence() || continuous();
const asyncCapture = () => sentence() || continuous();
const prerecorded = () => ui.mode.value === "prerecorded";
const uploading = () => ui.mode.value === "upload";
const sampling = () => Number($("sampling").value);
const say = text => { ui.status.textContent = text; };

async function api(path, body) {
  const headers={"X-Session":owner};
  if (capabilities?.token) headers["X-Control"]=capabilities.token;
  const response = await fetch(`/api/${path}`, body === undefined ? {headers} : {
    method:"POST", headers:{...headers,"Content-Type":"application/json"}, body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}

function render() {
  ui.partial.textContent = partial || "—";
  $("stable").textContent = stable || "—";
  ui.finals.replaceChildren(...finals.map(text => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
  ui["no-finals"].hidden = finals.length > 0;
  ui.copy.disabled = !finals.length && !partial;
  ui.start.disabled = !capabilities || active || busy ||
    ((camera() || prerecorded() || uploading()) && !capabilities.live) ||
    (uploading() && !$("upload").files[0]) ||
    (sentence() && !capabilities.gpu?.runtime?.sentence_frames) ||
    (continuous() && !capabilities.gpu?.runtime?.continuous_translation) ||
    (prerecorded() && (!catalog[ui.track.value]?.available || !selectedSegment()?.fits_window)) ||
    (!camera() && !prerecorded() && !uploading() && !ui.track.value);
  ui.stop.disabled = !active || busy;
  ui.commit.disabled = !camera() || !active || busy ||
    (sentence() && sentenceFrames < Math.ceil(.5 * captureFps));
  ui.mode.disabled = active || busy;
  ui.track.disabled = active || busy;
  $("segment").disabled = active || busy;
  $("sampling").disabled = active || busy;
  for (const id of ["continuous-rate","context-ms","interval-ms"]) $(id).disabled = active || busy;
  $("upload").disabled = busy;
  $("inspect-video").disabled = busy || !capabilities || !$("upload").files[0];
  renderGPU();
  ui.start.textContent=sentence()?"Start Signing":continuous()?"Start continuous test":live()?"Start Live Test":uploading()?"Translate video":prerecorded()?"Translate sentence":"Play";
  ui.commit.textContent=sentence()?"Translate":continuous()?"Finalize sentence":"Commit sentence";
  ui.stop.textContent=camera()?"End Test and Stop GPU":"Pause";
  if(camera() && !active) $("recordStart").disabled=true;
}

function display(event) {
  if (!event) return;
  if (event.kind === "draft") {
    draftSegment = event.segment;
    partial = event.provisional;
    stable = event.stable;
  }
  if (event.kind === "partial") partial = event.text;
  if (event.kind === "uncertain") {
    if (!continuous() || draftSegment === event.segment) partial = stable = "";
    say(camera() ? (event.reason === "capture_gap" ? "Capture gap. Translation requires a complete sentence." :
      "Sentence not committed. Try a shorter, clearly framed signing turn.") : "Replay: sentence was not committed.");
  }
  if (event.kind === "final") {
    finals.push(event.text);
    if (!continuous() || draftSegment === event.segment) partial = stable = "";
    say(camera() ? "Sentence committed." : "Replay: recorded final caption.");
  }
  render();
}

function receive(event) {
  if (event?.kind === "continuous_events") {
    for (const item of event.events) {
      evidenceEvent(item);
      display(item);
    }
    return;
  }
  evidenceEvent(event);
  display(event);
}

function changeMode() {
  $("recorded").pause();
  if (!uploading() && uploadUrl) {
    URL.revokeObjectURL(uploadUrl);
    uploadUrl = undefined;
    $("recorded").removeAttribute("src");
  }
  $("recorded").controls = prerecorded() || uploading();
  if(camera()) $("recorded").hidden=true;
  $("replayTools").hidden=camera() || prerecorded() || uploading();
  $("sampling-label").hidden= !sentence() && !uploading();
  for (const id of ["continuous-rate-label","context-label","interval-label","stable-block"]) $(id).hidden = !continuous();
  $("partial-label").textContent = continuous() ? "Provisional caption" : "Partial caption";
  $("final-label").textContent = continuous() ? "Manually finalized captions" : "Committed captions";
  $("sampling-auto").hidden = $("sampling-auto").disabled = !uploading();
  if (!uploading() && $("sampling").value === "auto") $("sampling").value = "6";
  $("upload-label").hidden=$("inspect-video").hidden=$("uploadMeta").hidden=!uploading();
  $("segment-label").hidden=!prerecorded();
  $("prerecordedReference").hidden=!prerecorded();
  $("saved-prediction").hidden = true;
  if (!camera() && stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
    ui.video.srcObject = null;
  }
  ui["mode-label"].textContent = uploading() ? "Upload Video & Translate" : sentence() ? "Sign & Translate" : continuous() ? "Continuous Translation (experimental)" : live() ? "Live camera" : prerecorded() ? "Prerecorded translation" : "Recorded replay";
  ui["mode-label"].classList.toggle("live", camera());
  ui["track-label"].hidden = camera() || uploading();
  ui.preview.hidden = !camera();
  ui.video.hidden = !stream;
  ui.empty.hidden = !!stream;
  ui["empty-title"].textContent = camera() ? "Camera preview" : "Recorded replay";
  ui["empty-text"].textContent = camera() ? "Enable your camera to preview the shot." :
    prerecorded() ? "Choose an annotated sentence to preview its source video." :
      "Play the actual caption events from the Phase 2 evaluation.";
  if (prerecorded()) ui["empty-title"].textContent = "Prerecorded translation";
  say(camera() ? (capabilities?.live ? (sentence() ? "Capture one complete sentence, then click Translate." :
    "Live model connected. Preview uses a reduced frame rate.") :
    "Camera preview is available. Live translation needs the GPU backend.") :
    prerecorded() ? "Choose a complete annotated sentence. Frames are processed at their source cadence." :
    "Recorded model outputs. Camera frames are not used.");
  partial = stable = ""; draftSegment = undefined; finals = [];
  updateTrackOptions();
  if (continuous()) say("Experimental rolling captions. Click Finalize sentence after each complete sentence.");
  if(uploading()) {
    ui["empty-title"].textContent = "Local ASL video";
    ui["empty-text"].textContent = "Select one complete sentence. Inspect the video locally or attach the GPU to translate.";
    say("Video frames are decoded locally. Only poses are sent to the guarded worker.");
    showUpload();
  } else if(prerecorded()) selectPrerecordedTrack();
  else if(!camera()) selectTrack();
  render();
}

async function preview() {
  if (stream?.active && ui.video.videoWidth) return;
  stream?.getTracks().forEach(track=>track.stop());
  stream = await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}}, audio:false});
  ui.video.srcObject = stream;
  try {await ui.video.play();}
  catch(e) {stream.getTracks().forEach(track=>track.stop());stream=null;ui.video.srcObject=null;throw e;}
  ui.video.hidden = false;
  ui.empty.hidden = true;
}
window.addEventListener("pagehide",()=>stream?.getTracks().forEach(track=>track.stop()));

function showUpload() {
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = undefined;
  const file = $("upload").files[0], video = $("recorded");
  $("uploadMeta").textContent = "";
  video.hidden = !file;
  ui.empty.hidden = !!file;
  if (file) {
    video.src = uploadUrl = URL.createObjectURL(file);
    video.onerror = () => {
      if (uploading()) {
        video.hidden = true;
        ui.empty.hidden = false;
      }
    };
  } else video.removeAttribute("src");
  render();
}

async function videoUpload(translate) {
  const file = $("upload").files[0];
  const extension = file?.name.match(/\.[a-z0-9]{1,8}$/i)?.[0];
  if (!extension || !file.size || file.size > 64 * 1024**2) throw Error("Select a video file up to 64 MiB.");
  const showMetadata = video => {
    $("uploadMeta").textContent = (video.duration_ms / 1000).toFixed(2) +
      " s · " + video.source_fps.toFixed(2) + " FPS source";
  };
  const response = await fetch("/api/upload-" + (translate ? "translate" : "preview"), {
    method:"POST", body:file,
    headers:{"Content-Type":"application/octet-stream", "X-Control":capabilities.token,
      "X-Session":owner, "X-Video-Extension":extension, "X-Sample-Fps":$("sampling").value},
  });
  if (!response.ok) throw Error((await response.json()).error);
  if (!translate) {
    showMetadata((await response.json()).video);
    say("Video metadata inspected locally. No model ran.");
    return;
  }
  let complete = false, buffer = "";
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    buffer += chunk;
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const message = JSON.parse(buffer.slice(0, newline));
      buffer = buffer.slice(newline + 1);
      if (message.error) throw Error(message.error);
      if (message.stage === "extracting") {
        showMetadata(message.video);
        say(`Extracting poses locally at ${message.sample_fps} FPS. Keep this tab open.`);
      } else if (message.stage === "translating") say("Translating the complete pose window with Uni-Sign…");
      else if (message.stage === "complete") {
        complete = true;
        const {pose, event} = message;
        if (event.kind === "final") finals.push(event.text);
        $("metrics").textContent = `${pose.frames}/${pose.decoded_frames} decoded frames sampled · ${pose.sample_fps} FPS · ` +
          `Pose median ${Math.round(pose.pose_p50_ms)} ms · Model ${Math.round(event.work_ms ?? 0)} ms · Total ${Math.round(message.elapsed_ms)} ms`;
        say(event.kind === "final" ? "Translation complete." : "No valid caption for this sentence.");
      }
    }
  }
  if (!complete) throw Error("Video processing ended without a result");
}

function captureFrame(now, presentedFrame, sourceTime = now) {
  if (!active || sentenceClosed || !ui.video.videoWidth || presentedFrame <= lastPresentedFrame) return;
  if (asyncCapture()) captureBase ??= sourceTime;
  const at_ms = asyncCapture() ? sourceTime - captureBase : now - beginning;
  if (at_ms < 0 || at_ms >= 60_000) return;
  const slot = Math.floor((at_ms + .001) * captureFps / 1000);
  if (slot <= lastSlot) return;
  if (sentence() && slot >= sentenceLimit) {
    if (frameCallback !== undefined) ui.video.cancelVideoFrameCallback(frameCallback);
    clearInterval(timer);
    frameCallback = undefined;
    sentenceClosed = true;
    sendNextFrame();
    say(sentenceGap ? "Capture incomplete. End the test and retry at a lower sampling rate." :
      "Capture complete. Click Translate.");
    render();
    return;
  }
  if (sentence() && slot !== lastSlot + 1 && !sentenceGap) {
    sentenceGap = true;
    say("A scheduled camera slot was missing. End the test and retry at a lower sampling rate.");
  }
  lastSlot = slot;
  lastPresentedFrame = presentedFrame;
  if (frameQueue.length >= (asyncCapture() ? Math.max(maxQueuedFrames, captureFps / 2) : maxQueuedFrames)) {
    bufferDrops++;
    if (sentence()) {
      sentenceGap = true;
      evidenceEvent({kind:"telemetry", reason:"capture_buffer_overflow", slot});
      say("The processing queue filled. End the test and retry at a lower sampling rate.");
      return;
    }
    if (commitCutoff !== undefined && frameQueue[0].slot <= commitCutoff) {
      evidenceEvent({kind:"telemetry", reason:"capture_buffer_overflow", slot});
      return;
    }
    const discarded = frameQueue.shift();
    evidenceEvent({kind:"telemetry", reason:"capture_buffer_overflow", slot:discarded.slot});
  }
  const width = Math.min(640, ui.video.videoWidth);
  const height = Math.round(width * ui.video.videoHeight / ui.video.videoWidth);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  const encodeStart = performance.now();
  context.drawImage(ui.video, 0, 0, canvas.width, canvas.height);
  const frame = {slot, at_ms, captured:now};
  frameQueue.push(frame);
  if (asyncCapture()) {
    if (sentence()) {
      sentenceFrames++;
      if (sentenceFrames === Math.ceil(.5 * captureFps)) render();
    }
    const generation = epoch;
    frame.encoding = new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", .8)).then(blob => {
      if (!blob || blob.size > 187_500) throw Error("JPEG exceeds the frame limit");
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(blob);
      });
    }).then(jpeg => {
      frame.jpeg = jpeg;
      frame.captureEncodeMs = performance.now() - encodeStart;
    }).catch(() => {
      if (epoch === generation) {
        if (sentence()) {
          sentenceGap = true;
          say("A camera frame could not be encoded. End the test and retry.");
        } else {
          const index = frameQueue.indexOf(frame);
          if (index >= 0) frameQueue.splice(index, 1);
          evidenceEvent({kind:"telemetry", reason:"capture_encode_failed", slot});
        }
      }
    }).finally(() => {
      if (epoch === generation) sendNextFrame();
    });
  } else {
    frame.jpeg = canvas.toDataURL("image/jpeg", .8).split(",")[1];
    frame.captureEncodeMs = performance.now() - encodeStart;
  }
  sendNextFrame();
}

function sendNextFrame(flush = false) {
  if (pending || !active || !frameQueue.length || (sentence() && sentenceGap)) return;
  let count = 0;
  while (count < batchSize && frameQueue[count]?.jpeg &&
         (commitCutoff === undefined || frameQueue[count].slot <= commitCutoff)) count++;
  if (!count) return;
  if (asyncCapture() && !sentenceClosed && !flush && count < batchSize && commitCutoff === undefined) {
    sentenceBatchTimer ??= setTimeout(() => {
      sentenceBatchTimer = undefined;
      sendNextFrame(true);
    }, 1.1 * 1000 / captureFps);
    return;
  }
  clearTimeout(sentenceBatchTimer);
  sentenceBatchTimer = undefined;
  const frames = frameQueue.splice(0, count);
  const generation = epoch;
  pending = deliverFrames(frames, generation).catch(async error => {
    if (epoch === generation) {
      await endTest("Frame or connection failure","frame_failed");
      say(error.message);
    }
  }).finally(() => {
    pending = null;
    if (epoch === generation) sendNextFrame();
  });
}

async function deliverFrames(frames, generation) {
  const sent=performance.now();
  const request = frames.map(({slot, at_ms, jpeg}) => ({slot, at_ms, jpeg}));
  const results = batchSize > 1 ? (await api("frames", {frames:request})).frames :
    [await api("frame", request[0])];
  if (!Array.isArray(results) || results.length !== frames.length ||
      (batchSize > 1 && results.some((value,i) => value.slot !== frames[i].slot || value.at_ms !== frames[i].at_ms))) {
    throw Error("Frame batch did not match the original capture timestamps");
  }
  if (epoch !== generation) return;
  const roundTrip=performance.now()-sent;
  for (const [index, result] of results.entries()) {
      const {slot, at_ms, captured, captureEncodeMs} = frames[index];
      frameMetric({slot,atMs:at_ms,batchSize:frames.length,roundTripMs:roundTrip,queueMs:Math.max(0,sent-captured-captureEncodeMs),captureEncodeMs,poseMs:result.pose_ms,
        jpegMs:result.jpeg_ms,workerMs:result.worker_ms,
        modelMs:result.event?.work_ms,dropped:result.dropped,bufferDrops});
      receive(result.event);
      const continuousResult = result.event?.kind === "continuous_events";
      const decode = continuousResult ? [...result.event.events].reverse().find(event => event.work_ms !== undefined) : result.event;
      const work = decode?.work_ms;
      const backlog = continuousResult ? ` · coalesced previews ${result.event.stats.coalesced_previews ?? 0}` : "";
      $("metrics").textContent=`Batch ${frames.length} · round trip ${Math.round(roundTrip)} ms · pose ${Math.round(result.pose_ms||0)} ms · model ${work === undefined ? "no result in batch" : Math.round(work) + " ms"} · dropped slots ${result.dropped??0}${backlog}`;
  }
}

function beginCapture() {
  if (ui.video.requestVideoFrameCallback) {
    function next(now, frame) {
      if (!active || !camera() || sentenceClosed) return;
      const wall = frame.presentationTime ?? now;
      captureFrame(wall, frame.presentedFrames, Number.isFinite(frame.mediaTime) ? frame.mediaTime * 1000 : wall);
      if (active && !sentenceClosed) frameCallback = ui.video.requestVideoFrameCallback(next);
    }
    frameCallback = ui.video.requestVideoFrameCallback(next);
  } else {
    timer = setInterval(() => captureFrame(performance.now(),
      ui.video.getVideoPlaybackQuality().totalVideoFrames), 40);
  }
}

function pollContinuous() {
  if (!active || busy || !continuous() || pending || frameQueue.length) return;
  const generation = epoch;
  pending = api("poll", {}).then(({event}) => {
    if (epoch === generation) receive(event);
  }).catch(async error => {
    if (epoch === generation) {
      await endTest("Continuous connection failed", "connection");
      say(error.message);
    }
  }).finally(() => {
    pending = null;
    if (epoch === generation) sendNextFrame();
  });
}

function selectTrack() {
  const name=ui.track.value, entry=catalog[name], video=$("recorded");
  if(!name) return;
  position=0;
  duration=Math.max((tracks[name]?.at(-1)?.emit_ms||0)/1000, entry?entry.source.frames/entry.source.source_fps:0);
  $("seek").max=duration;
  video.hidden=!entry?.available; ui.empty.hidden=!!entry?.available;
  if(entry?.available) {video.src="/media/"+encodeURIComponent(name); video.currentTime=entry.source.source_start_ms/1000;}
  else ui["empty-text"].textContent=name === "Illustrative caption replay" ?
    "Illustrative caption timeline. No model runs in this mode." :
    "Original footage unavailable locally. Caption timeline only.";
  paintReplay();
}

function updateTrackOptions() {
  const selected = ui.track.value;
  const ids = prerecorded()
    ? Object.keys(catalog).filter(id => catalog[id].available && catalog[id].segments.length)
    : [...new Set([...Object.keys(tracks), ...Object.keys(catalog).filter(id => catalog[id].available)])];
  ui.track.replaceChildren(...ids.map(id => new Option(
    id.startsWith("fzue") ? "Roller derby" : id.startsWith("G3OM") ? "Flight school" : id, id)));
  if (ids.includes(selected)) ui.track.value = selected;
}

function selectedSegment() {
  const value = $("segment").value;
  return value === "" ? null : catalog[ui.track.value]?.segments[Number(value)];
}

function showSavedPrediction(segment) {
  const node = $("saved-prediction");
  node.hidden = !segment?.saved_prediction;
  node.textContent = node.hidden ? "" : "Saved complete-clip model output · " + segment.saved_prediction;
}

function selectPrerecordedTrack() {
  const entry = catalog[ui.track.value];
  const segments = entry?.segments ?? [];
  $("segment").replaceChildren(...segments.map((segment,index) => {
    const duration = ((segment.end_ms - segment.start_ms) / 1000).toFixed(1);
    return new Option(`Sentence ${index+1} · ${duration} s${segment.fits_window ? "" : " · playback only"}`, index);
  }));
  const preferred = segments.findIndex(segment => segment.fits_window);
  if (preferred >= 0) $("segment").value = String(preferred);
  if (!entry) say("No local research recordings found. Restore the authorized catalog and MP4s.");
  else say(capabilities?.live ? "Choose Play to preview or Translate sentence to run inference." :
    "Video, reference and saved model output are available offline. Translation requires the guarded GPU.");
  showPrerecordedSentence();
}
function paintReplay() {
  const rows=tracks[ui.track.value]||[], entry=catalog[ui.track.value];
  partial=""; finals=[];
  for(const e of rows) {
    if(e.emit_ms>position*1000) break;
    if(e.kind==="final") finals.push(e.text);
    partial=e.kind==="partial"?e.text:"";
  }
  const ref=entry?.segments.find(s=>position*1000>=s.start_ms && position*1000<s.end_ms);
  $("reference").textContent=(ref?.reference||"—").replaceAll("\u00e2\u0080\u0099","’");
  showSavedPrediction(ref);
  $("seek").value=position; $("progress").textContent=position.toFixed(1)+" / "+duration.toFixed(1)+" s";
  render();
}
function seek(to) {
  position=to; beginning=performance.now()-position*1000;
  const entry=catalog[ui.track.value];
  if(entry?.available) {
    const span=entry.source.frames/entry.source.source_fps;
    $("recorded").currentTime=entry.source.source_start_ms/1000+Math.min(to,span-1/entry.source.source_fps);
    if(active && to<span) $("recorded").play().catch(e=>say(e.message));
    if(to>=span) $("recorded").pause();
  }
  paintReplay();
}
async function runReplay() {
  if(position>=duration) seek(0);
  const entry=catalog[ui.track.value], video=$("recorded");
  beginning=performance.now()-position*1000;
  if(entry?.available && position<entry.source.frames/entry.source.source_fps) {
    video.currentTime=entry.source.source_start_ms/1000+position;
    await video.play();
  }
  timer=setInterval(()=>{
    const span=entry?entry.source.frames/entry.source.source_fps:0;
    if(entry?.available && position<span && !video.ended) {
      position=Math.max(0,video.currentTime-entry.source.source_start_ms/1000);
      beginning=performance.now()-position*1000;
      if(position>=span) {video.pause();video.currentTime=(entry.source.source_start_ms/1000)+span-1/entry.source.source_fps;}
    } else position=(performance.now()-beginning)/1000;
    if(position>=duration) {position=duration;video.pause();clearInterval(timer);active=false;say("Recorded replay complete.");}
    paintReplay();
  },32);
}

async function start() {
  if (ui.start.disabled) return;
  busy = true;
  render();
  try {
    if (uploading()) {
      partial = "";
      finals = [];
      say("Sending the selected file to the local decoder…");
      await videoUpload(true);
      return;
    }
    if (prerecorded()) {
      partial = "";
      finals = [];
      say("Extracting poses from the complete sentence, then running Uni-Sign…");
      const result = await api("translate-video", {track:ui.track.value,segment:Number($("segment").value)});
      if (result.error) throw Error(result.error);
      if (result.event.kind === "final") finals.push(result.event.text);
      say(result.event.kind === "final" ? "Prerecorded translation complete." :
        "Uni-Sign did not produce a valid caption for this sentence.");
      $("metrics").textContent = `${result.pose.frames} real frames · ${result.pose.source_fps} FPS source · ` +
        `Pose ${result.pose.pose_work_fps.toFixed(2)} FPS · Model ${Math.round(result.event.work_ms ?? 0)} ms`;
      return;
    }
    if (camera()) {
      await preview();
      if (!ui.video.requestVideoFrameCallback && !ui.video.getVideoPlaybackQuality) {
        throw Error("This browser cannot identify distinct camera frames");
      }
      const rate = continuous() ? Number($("continuous-rate").value) : sentence() ? sampling() : undefined;
      const supported = capabilities.gpu?.runtime?.sentence_rates ?? [6];
      if (asyncCapture() && !supported.includes(rate)) throw Error("This worker does not support the selected rate. Reattach with the upgraded worker.");
      if (asyncCapture() && rate > 6 && !ui.video.requestVideoFrameCallback) {
        throw Error("Higher sampling rates need a browser with video-frame callbacks");
      }
      const config = continuous() ? {context_ms:Number($("context-ms").value), interval_ms:Number($("interval-ms").value)} : {};
      const mode = continuous() ? "continuous" : sentence() ? "sentence" : "live";
      const session = await api("start", {mode, sample_fps:rate, ...config});
      const runtime = session.runtime ?? {};
      batchSize = runtime.batch_frames === 3 ? 3 : 1;
      captureFps = asyncCapture() ? session.capture_fps ?? runtime.sentence_fps : capabilities.fps;
      sentenceLimit = sentence() ? captureFps * 8 : 0;
      if (asyncCapture() && (captureFps !== rate || batchSize !== 3)) {
        throw Error("This worker does not support the selected camera mode");
      }
      sentenceClosed = false;
      sentenceFrames = 0;
      sentenceGap = false;
      beginEvidence({...runtime, ...config}, captureFps, mode);
      beginning = performance.now();
      deadlineTimer=setTimeout(()=>endTest("60-second deadline","test_deadline"),60000);
      $("recordStart").disabled=false;
      if($("recordEnabled").checked) {
        try {startRecording(ui.video,()=>partial||finals.at(-1)||"");} catch(e){$("recordStatus").textContent=e.message;}
      }
      lastSlot = -1;
      lastPresentedFrame = -1;
      bufferDrops = 0;
      captureBase = null;
      frameQueue.length = 0;
      say(sentence() ? "Sign one sentence within 8 seconds, then click Translate." :
        "Live capture running. Commit each completed sentence.");
    } else {
      await runReplay();
      say(ui.track.value === "Illustrative caption replay" ? "Playing the illustrative caption timeline." :
        tracks[ui.track.value]?.length ? "Playing saved model output. No model is running." :
          "Playing recorded footage. This track has no saved replay timeline.");
    }
    epoch++;
    if(camera()) {partial = stable = ""; draftSegment = undefined; finals = [];}
    active = true;
    if(camera()) beginCapture();
    if(continuous()) pollTimer = setInterval(pollContinuous, 250);
  } catch (error) {
    say(error.message);
    if(camera() && capabilities.gpu?.can_stop) {
      await endTest("Live test could not start","connection");
    }
  } finally {
    busy = false;
    render();
  }
}

async function control(action) {
  if (busy || !active) return;
  busy = true;
  if ((live() || continuous()) && action === "commit") commitCutoff = lastSlot;
  render();
  try {
    if (continuous() && ["commit", "stop"].includes(action)) {
      const generation = epoch;
      commitCutoff = lastSlot;
      if (action === "stop") sentenceClosed = true;
      await Promise.all(frameQueue.filter(frame => frame.slot <= commitCutoff).map(frame => frame.encoding));
      if (!active || generation !== epoch) return;
      sendNextFrame(true);
      while (pending && generation === epoch) await pending;
      if (!active || generation !== epoch) return;
      if (action === "stop") { await endTest("Ended by operator"); return; }
      while (active && generation === epoch) {
        const {event} = await api("commit", {cutoff:commitCutoff});
        if (generation !== epoch) return;
        receive(event);
        if (!event?.commit_busy) {
          partial = stable = ""; draftSegment = undefined;
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 125));
      }
      return;
    }
    if (sentence() && action === "commit") {
      sentenceClosed = true;
      evidenceEvent({kind:"telemetry", reason:"sentence_translate_requested", frames:sentenceFrames});
      const generation = epoch;
      await Promise.all(frameQueue.map(frame => frame.encoding));
      if (!active || epoch !== generation) return;
      if (sentenceGap) {
        const event = {kind:"uncertain", reason:"capture_gap"};
        evidenceEvent(event);
        display(event);
        await endTest("Incomplete sentence capture");
        return;
      }
      say("Translating your complete sentence…");
      sendNextFrame(true);
      while (pending && epoch === generation) await pending;
      if (!active || epoch !== generation) return;
      const {event} = await api("commit", {});
      if (epoch !== generation) return;
      evidenceEvent(event);
      display(event);
      await endTest("Sign & Translate complete");
      return;
    }
    if(action!=="stop" || !camera()) {
      while (pending) await pending;
      if (!active) return;
    }
    if(camera() && action==="stop") {await endTest("Ended by operator");return;}
    if (live()) {const event=(await api(action, {})).event; evidenceEvent(event);display(event);}
    if (action === "stop") {
      active = false;
      epoch++;
      clearInterval(timer);
      $("recorded").pause();say("Recorded replay paused.");
    }
  } catch (error) {
    if (sentence() && active) await endTest("Sentence translation failed","frame_failed");
    say(error.message);
  } finally {
    commitCutoff = undefined;
    if (live() || continuous()) sendNextFrame();
    busy = false;
    render();
  }
}

ui.mode.addEventListener("change", changeMode);
$("upload").onchange = showUpload;
$("inspect-video").onclick = async () => {
  busy = true;
  render();
  say("Inspecting the selected video locally…");
  try { await videoUpload(false); }
  catch (error) { say(error.message); }
  finally { busy = false; render(); }
};
ui.track.onchange=()=>prerecorded()?selectPrerecordedTrack():selectTrack();
function showPrerecordedSentence() {
  const entry=catalog[ui.track.value], segment=selectedSegment();
  $("prerecordedReference").textContent = segment ? "English reference · " +
    segment.reference.replaceAll("\u00e2\u0080\u0099","’") : "";
  showSavedPrediction(segment);
  $("recorded").pause();
  if (segment && entry.available) {
    const video=$("recorded"), url="/media/"+encodeURIComponent(ui.track.value);
    if (video.getAttribute("src") !== url) video.src=url;
    video.currentTime=(entry.source.source_start_ms+segment.start_ms)/1000;
    video.hidden=false;
    ui.empty.hidden=true;
  } else {
    $("recorded").hidden=true;
    ui.empty.hidden=false;
  }
  render();
}
$("segment").onchange=showPrerecordedSentence;
$("recorded").addEventListener("play", () => {
  const segment = prerecorded() && selectedSegment(), video = $("recorded");
  if (!segment) return;
  const offset = catalog[ui.track.value].source.source_start_ms;
  if (video.currentTime < (offset + segment.start_ms) / 1000 ||
      video.currentTime >= (offset + segment.end_ms) / 1000)
    video.currentTime = (offset + segment.start_ms) / 1000;
});
$("recorded").addEventListener("timeupdate", () => {
  const segment = prerecorded() && selectedSegment(), video = $("recorded");
  if (!segment || video.paused) return;
  const offset = catalog[ui.track.value].source.source_start_ms;
  if (video.currentTime >= (offset + segment.end_ms) / 1000) video.pause();
});
$("seek").oninput=()=>seek(Number($("seek").value));
$("restart").onclick=()=>{seek(0);if(!active) start();else if(catalog[ui.track.value]?.available) $("recorded").play().catch(e=>say(e.message));};
async function endTest(reason,stopReason,alreadyStopping=false) {
  if(finishing) return;
  finishing=true;clearInterval(timer);clearTimeout(deadlineTimer);epoch++;
  clearInterval(pollTimer);
  clearTimeout(sentenceBatchTimer);
  sentenceBatchTimer = undefined;
  if (frameCallback !== undefined) ui.video.cancelVideoFrameCallback(frameCallback);
  frameCallback = undefined;
  commitCutoff = undefined;
  if (continuous() && frameQueue.length) evidenceEvent({kind:"telemetry",reason:"shutdown_unsubmitted_frames",frames:frameQueue.length});
  frameQueue.length = 0;
  active=false;render();
  const stopFallback=stopReason||alreadyStopping?null:setTimeout(()=>api("gpu/stop",{reason:"finish_failed"}).catch(()=>{}),1200);
  try {
    if(stopReason) await api("gpu/stop",{reason:stopReason});
    else if(!alreadyStopping) { const response=await api("stop",{});receive(response.event); }
  } catch(e) {say(e.message);await api("gpu/stop",{reason:stopReason||"finish_failed"}).catch(()=>{});}
  finally {
    clearTimeout(stopFallback);
    try { await finishEvidence(evidenceGPU(capabilities?.gpu),reason); }
    catch(e){$("recordStatus").textContent="Evidence save failed: "+e.message;}
    stream?.getTracks().forEach(t=>t.stop());stream=null;ui.video.srcObject=null;ui.video.hidden=true;ui.empty.hidden=false;
    finishing=false;render();
  }
}
$("recordStart").onclick=()=>{try {startRecording(ui.video,()=>partial||finals.at(-1)||"");}catch(e){say(e.message);}};
$("recordStop").onclick=()=>stopRecording().catch(e=>say(e.message));
const money = value => `$${value.toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 9})}`;
const storageRate = row => {
  const input = $("gpuStorage");
  return input.value || input.validity.badInput ? input.valueAsNumber : row.storage;
};
const validStorage = row => Number.isFinite(storageRate(row)) && storageRate(row) > 0 && storageRate(row) >= row.storage;
const automatic = () => $("gpuPod").value === "@auto";
const runningPods = gpu => (gpu?.candidates ?? []).filter(row => row.status === "RUNNING");
const spendingCap = row => {
  const input = $("gpuCeiling").valueAsNumber;
  if (Number.isFinite(input) && input > 0) return Math.min(input, row.cap ?? input);
  return automatic() || $("gpuCeiling").value || $("gpuCeiling").validity.badInput ? NaN : row.cap;
};
// Avoid a binary floating-point carry changing the amount shown in the confirmation.
const approvedTotal = row => Number((row.rate + storageRate(row)).toPrecision(15));
const selectedPod = () => {
  const gpu = capabilities?.gpu;
  const rows = runningPods(gpu);
  if (!automatic()) return rows.find(row => row.pod === $("gpuPod").value);
  return rows.filter(row => !row.issue && validStorage(row) && (!gpu.active_pod || gpu.active_pod === row.pod) &&
    approvedTotal(row) <= spendingCap(row)).sort((a,b) => approvedTotal(a) - approvedTotal(b) || a.pod.localeCompare(b.pod))[0];
};

function automaticBlocker(gpu) {
  const rows = runningPods(gpu);
  if (!rows.length) return gpu.active_pod ? `Waiting for Pod ${gpu.active_pod} to be ready, or check its status in RunPod.` :
    gpu.discovery_detail || (gpu.key_configured ? "Start an existing Pod in RunPod. It will appear here once running." : "");
  const available = rows.filter(row => !gpu.active_pod || gpu.active_pod === row.pod);
  if (!available.length) return `Check active Pod ${gpu.active_pod} on the shared volume in RunPod.`;
  const eligible = available.filter(row => !row.issue);
  if (!eligible.length) return `${available[0].pod} · ${available[0].issue}. Select a Pod to see its details.`;
  if (!Number.isFinite(spendingCap(eligible[0]))) return "Enter a positive spending ceiling to select a Pod automatically.";
  const priced = eligible.filter(validStorage);
  if (!priced.length) return "Clear the storage override to use the calculated allowance, or enter a higher rate.";
  const cheapest = priced.reduce((a,b) => approvedTotal(a) < approvedTotal(b) ? a : b);
  return `No eligible Pod fits its ceiling. Lowest total is ${money(approvedTotal(cheapest))}/hour for ${cheapest.gpu} (${cheapest.pod}). Review the spending ceiling or select a Pod for details.`;
}

const evidenceGPU = gpu => gpu && Object.fromEntries(
  ["gpu","pod","began","seconds","bill_seconds","rate","rate_cap","current_rate","current_total","cost","state","detail",
   "approved_total","windows_guard","remote_guard"].map(field => [field, gpu[field]]));

function renderGPU() {
  const gpu = capabilities?.gpu;
  $("gpuConfig").hidden = !gpu;
  $("gpuPin").hidden = !gpu?.pin_command;
  $("emergency").disabled = !gpu?.can_stop && !gpuRequest;
  if (!gpu) {
    $("gpuStatus").textContent = "GPU controls are available in the Windows app.";
    $("gpuStart").disabled = true;
    return;
  }
  const rows = runningPods(gpu);
  const options = JSON.stringify(rows);
  if (options !== currentOptions) {
    const previous = $("gpuPod").value;
    $("gpuPod").replaceChildren(new Option("Automatic under ceiling", "@auto"),
      ...rows.map(row => new Option(`${row.gpu} · ${row.pod}`, row.pod)));
    if (rows.some(row => row.pod === previous)) $("gpuPod").value = previous;
    currentOptions = options;
  }
  if (!gpu.key_configured) $("gpuCredentials").open = true;
  $("gpuPinCommand").textContent = gpu.pin_command || "";
  const row = selectedPod();
  const total = row?.rate != null && validStorage(row) ? approvedTotal(row) : null;
  const ceiling = row ? spendingCap(row) : NaN;
  const conflict = gpu.active_pod && gpu.active_pod !== row?.pod;
  $("gpuQuote").textContent = row ? [
    automatic() ? `Selected ${row.gpu} · ${row.pod}` : null,
    "1 GPU · EUR-IS-1 · volume 4q8k7ibb17 at /workspace",
    row.rate != null ? `Compute ${money(row.rate)}/hour` : "Compute quote unavailable",
    row.storage != null ? `${row.disk} GB container disk · Allowance ${money(row.storage)}/hour` : null,
    total != null ? `Total ${money(total)}/hour` : null,
    Number.isFinite(ceiling) ? `Ceiling ${money(ceiling)}/hour` : "Enter a spending ceiling",
    row.issue || (!validStorage(row) ? "Clear the storage override or enter at least the calculated allowance" :
      total > ceiling ? "Total exceeds the ceiling" : null),
    conflict ? `Shared volume in use by ${gpu.active_pod}` : null,
  ].filter(Boolean).join(" · ") : automaticBlocker(gpu);
  const configure = gpu.busy || gpuRequest;
  $("gpuStart").disabled = configure || !gpu.available || !row || !!row.issue || !!conflict ||
    !Number.isFinite(total) || !Number.isFinite(ceiling) || total > ceiling || active || busy;
  for (const id of ["gpuAuth","gpuKey","gpuRemember","gpuPod","gpuStorage","gpuPodId","gpuCeiling"]) $(id).disabled = configure;
  $("gpuForget").disabled = configure || !gpu.key_configured;
  $("gpuRefresh").disabled = configure || !gpu.key_configured;
  $("gpuLookup").disabled = configure || !gpu.key_configured || !$("gpuPodId").value.trim();
  $("gpuTrust").disabled = gpuRequest || !gpu.pin_command;
  const status = [];
  if (gpu.pod) {
    status.push(`${gpu.gpu} · ${gpu.pod}`, gpu.pod_status);
    if (gpu.approved_total != null) status.push(`Approved ${money(gpu.approved_total)}/hour`);
    if (gpu.began && Number.isFinite(gpu.current_total)) {
      status.push(`Current total ${money(gpu.current_total)}/hour`);
    }
    if (gpu.began) status.push(`${gpu.seconds}s elapsed`, `${gpu.remaining}s of 15m left`);
    if (gpu.setup_remaining != null) status.push(`${gpu.setup_remaining}s setup left`);
    if (gpu.test_remaining != null) status.push(`${gpu.test_remaining}s test left`);
    if (gpu.began) status.push(`${money(gpu.cost)} estimated`);
  }
  if (gpu.busy || gpu.pod) {
    status.push(`Windows watchdog ${gpu.windows_guard ? "armed" : "inactive"}`,
      `Pod watchdog ${gpu.remote_guard ? "armed" : "inactive"}`);
  }
  if (gpu.runtime?.pose_provider) {
    status.push(`Pose ${gpu.runtime.pose_provider}${gpu.runtime.pose_fallback ? " · " + gpu.runtime.pose_fallback : ""}`);
    if (Number.isFinite(gpu.runtime.warmup_ms)) status.push(`Model warmed in ${Math.round(gpu.runtime.warmup_ms)} ms`);
  }
  if (gpu.fingerprint && gpu.busy) status.push(gpu.fingerprint);
  const fallback = gpu.key_configured ? `${rows.length} running Pods found` : "Enter a scoped RunPod API key to find your Pods";
  const detail = gpu.state === "shutdown_unverified" ? "Shutdown needs verification" : gpu.detail;
  status.unshift(gpuRequest ? "Updating GPU Control Center…" : detail || (gpu.discovery_detail ? "Pod discovery complete" : fallback));
  if (gpu.state === "watching_delayed_start") {
    const seconds = gpu.start_remaining;
    status.push(seconds == null ? "Waiting for the Start response" :
      `Monitoring delayed startup · ${Math.floor(seconds / 60)}m ${seconds % 60}s left`);
    if (gpu.cancel_requested) status.push("Stop requested. A late start will be stopped when its generation is verified.");
  }
  $("gpuStatus").textContent = status.filter(Boolean).join(" · ");
  $("warning").textContent = gpu.state === "shutdown_unverified" ?
    `STOP UNVERIFIED. ${gpu.detail} ${gpu.pending_unknown ?
      `Check ${gpu.pending_pod || gpu.pod || "the selected Pod"} in RunPod, then use Stop GPU to reconcile.` :
      "Use Stop GPU to check RunPod again."}` : gpuError || discoveryError;
}

async function gpuAction(path, body, followup) {
  gpuRequest = true;
  gpuError = "";
  render();
  try {
    await api(path, body);
    if (followup) await followup();
    if (path === "gpu/discover" || path === "gpu/credentials") discoveryError = "";
  } catch (error) {
    gpuError = error.message;
  } finally {
    await refreshingGPU?.catch(() => {});
    await refreshGPU().catch(() => { gpuError ||= "Desktop connection lost. Check shutdown in RunPod."; });
    gpuRequest = false;
    render();
  }
}

$("gpuPod").onchange = $("gpuStorage").oninput = $("gpuPodId").oninput = $("gpuCeiling").oninput = renderGPU;
$("gpuAuth").onclick=()=>{
  const key = $("gpuKey").value;
  $("gpuKey").value = "";
  gpuAction("gpu/credentials", {key, remember:$("gpuRemember").checked},
    async () => { $("gpuCredentials").open = false; await api("gpu/discover", {}); });
};
$("gpuForget").onclick=()=>gpuAction("gpu/credentials",{forget:true});
$("gpuRefresh").onclick=()=>gpuAction("gpu/discover",{});
$("gpuLookup").onclick=()=>gpuAction("gpu/discover",{pod:$("gpuPodId").value.trim()});
$("gpuCopyCommand").onclick=async()=>{
  try { await navigator.clipboard.writeText($("gpuPinCommand").textContent); }
  catch { gpuError = "Select and copy the command above."; renderGPU(); }
};
$("gpuTrust").onclick=()=>{
  const output = $("gpuPinOutput").value;
  $("gpuPinOutput").value = "";
  gpuAction("gpu/pin",{trusted:true, output});
};
$("gpuStart").onclick=()=>{
  const row = selectedPod();
  if ($("gpuStart").disabled || !row) return;
  const total = approvedTotal(row);
  const ceiling = spendingCap(row);
  if (!confirm(`Attach to this running Pod and authorize its shutdown?\n\n${row.gpu} · ${row.pod} · ${row.status}${row.generation ? "\nStarted " + row.generation : ""}
1 GPU · EUR-IS-1 · volume 4q8k7ibb17 at /workspace
Total ${money(total)}/hour, including ${money(storageRate(row))}/hour for the container disk.
Ceiling ${money(ceiling)}/hour. The shared network volume is billed separately.
Shutdown begins before 15 minutes from the actual Pod start.`)) return;
  if (!prerecorded() && !sentence() && !uploading() && !continuous()) {
    ui.mode.value = "live";
    changeMode();
  }
  gpuAction("gpu/start",{confirmed:true,pod:row.pod,status:row.status,generation:row.generation,
                         compute:row.rate,storage:storageRate(row),total,ceiling});
};
$("emergency").onclick=async()=>{
  const gpu = capabilities?.gpu;
  let console_confirmed = false;
  if (gpu?.pending_unknown) {
    if (gpu.pending_remaining > 0) {
      gpuError = `The delayed-start window has ${gpu.pending_remaining}s left. Check again once it ends.`;
      return renderGPU();
    }
    console_confirmed = confirm(`Did you check the RunPod console and verify ${gpu.pending_pod} is Exited with no pending Start?`);
    if (!console_confirmed) return;
  }
  try {
    await api("gpu/stop",{console_confirmed});
    if(active&&camera()) await endTest("Emergency stop",null,true);
    await refreshGPU();
  } catch {
    gpuError = "Shutdown unverified. Stop the selected Pod in the RunPod console.";
    renderGPU();
  }
};
function refreshGPU() {
  if (refreshingGPU) return refreshingGPU;
  refreshingGPU = (async () => {
    const last=capabilities?.gpu;
    capabilities=await api("status");
    const gpu=capabilities.gpu;
    if(gpu) {
      if(active && camera() && !gpu.ready) await endTest(gpu.detail||"Backend disconnected",null,true);
      if(["stopped","shutdown_unverified"].includes(gpu.state)&&last?.state!==gpu.state) await updateCost(evidenceGPU(gpu));
    }
    if(live()) ui["mode-label"].textContent=active?"Live inference":capabilities.live?"Live model ready":"Camera preview · disconnected";
    render();
  })().finally(() => { refreshingGPU = undefined; });
  return refreshingGPU;
}
async function discoverRunningPods() {
  const gpu = capabilities?.gpu;
  if (document.hidden || discoveringGPU || gpuRequest || !gpu?.key_configured || !gpu.available) return;
  discoveringGPU = true;
  try {
    await api("gpu/discover", {});
    discoveryError = "";
    await refreshingGPU?.catch(() => {});
    await refreshGPU();
  } catch (error) {
    if (!gpuRequest && capabilities?.gpu?.available) discoveryError = error.message;
    renderGPU();
  } finally {
    discoveringGPU = false;
  }
}
ui.preview.addEventListener("click", () => preview().catch(error => say(error.message)));
ui.start.addEventListener("click", start);
ui.stop.addEventListener("click", () => control("stop"));
ui.commit.addEventListener("click", () => control("commit"));
ui.copy.addEventListener("click", async () => {
  try {
    const content = [...finals, ...(partial ? [`[Partial] ${partial}`] : [])].join("\n");
    await navigator.clipboard.writeText(camera() || prerecorded() ? content : `[Recorded replay]\n${content}`);
    say("Caption text copied.");
  } catch (error) { say(error.message); }
});
document.addEventListener("keydown", event => {
  if (event.repeat) return;
  if (event.code === "F8") {
    event.preventDefault();
    active ? control("stop") : start();
  } else if (event.ctrlKey && event.code === "Enter" && camera() && !ui.commit.disabled) {
    event.preventDefault();
    control("commit");
  }
});

try {
  [capabilities, tracks,catalog] = await Promise.all([api("status"), api("replay"),api("catalog")]);
  changeMode();
  discoverRunningPods();
  setInterval(discoverRunningPods, 8000);
  document.addEventListener("visibilitychange", discoverRunningPods);
  setInterval(()=>refreshGPU().catch(()=>{
    capabilities.live=false;
    if(capabilities.gpu) {
      capabilities.gpu.available=false;
      gpuError="Connection lost. Verify shutdown in the RunPod console.";
    }
    if(active&&camera()) endTest("Connection lost","connection");
    render();
  }),2000);
} catch (error) { say(error.message); }
