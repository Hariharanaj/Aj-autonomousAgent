"use client";

import React, { memo, useState, useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import { Send, Bot, Code, Zap, Brain, Mic } from "lucide-react";

type Message = {
  role: "user" | "assistant";
  content: string;
};

// Memoized so each streamed token re-parses only the message being written, not
// every earlier answer in the conversation.
const AssistantMarkdown = memo(function AssistantMarkdown({ content }: { content: string }) {
  return (
    <div className="prose prose-invert prose-sm max-w-none">
      <ReactMarkdown>{content}</ReactMarkdown>
    </div>
  );
});

const API = "http://127.0.0.1:8010";

// Recording stops by itself after a pause, so one click is enough.
const PAUSE_MS = 1500;
const NO_SPEECH_MS = 8000;
const MAX_RECORDING_MS = 30000;

/** Read a reply aloud, without markdown or emoji, and not at length. */
function speak(markdown: string) {
  if (!("speechSynthesis" in window)) return;
  const plain = markdown
    .replace(/```[\s\S]*?(```|$)/g, " The code is on screen. ")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[*_`#>|]/g, "")
    .replace(/\p{Extended_Pictographic}|\uFE0F/gu, "")
    .replace(/\s+/g, " ")
    .trim();
  const short = plain.length > 300 ? `${plain.slice(0, 300).replace(/\s\S*$/, "")}. The rest is on screen.` : plain;
  window.speechSynthesis.cancel();
  if (short) window.speechSynthesis.speak(new SpeechSynthesisUtterance(short));
}

function microphoneError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError") {
    return "AJ can't use the microphone. Allow it for this page in your browser, and for the browser in System Settings → Privacy & Security → Microphone.";
  }
  if (name === "NotFoundError") return "No microphone was found.";
  return "AJ couldn't start the microphone.";
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [mode, setMode] = useState("auto");
  const [isListening, setIsListening] = useState(false);
  
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  // The backend creates a thread on the first message. Sending its ID back is what
  // gives AJ memory and lets a "yes" match the action it asked about.
  const threadIdRef = useRef<string | null>(null);

  // Microphone button: idle → recording → transcribing → idle
  const [voice, setVoice] = useState<"idle" | "starting" | "recording" | "transcribing">("idle");
  const stopRecordingRef = useRef<(() => void) | null>(null);
  useEffect(() => () => stopRecordingRef.current?.(), []);

  // ── Wake Word Polling ────────────────────────────────────────────────────────
  useEffect(() => {
    let inFlight = false;
    let resetTimer: ReturnType<typeof setTimeout> | undefined;
    const pollWake = async () => {
      if (inFlight) return; // don't stack requests when the backend is slow
      inFlight = true;
      try {
        const res = await fetch(`${API}/api/voice/status`);
        if (res.ok) {
          const data = await res.json();
          if (data.triggered) {
            // Wake word detected! Show mic animation and focus
            setIsListening(true);
            inputRef.current?.focus();
            clearTimeout(resetTimer);
            resetTimer = setTimeout(() => setIsListening(false), 5000); // Reset animation after STT
          }
        }
      } catch {
        // Ignore backend down
      } finally {
        inFlight = false;
      }
    };
    const interval = setInterval(pollWake, 500);
    return () => {
      clearInterval(interval);
      clearTimeout(resetTimer);
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // ── Send Message ─────────────────────────────────────────────────────────────
  const sendMessage = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!input.trim() || isLoading || voice !== "idle") return;
    setInput("");
    ask(input.trim(), false);
  };

  /** Ask AJ something. A spoken question also gets a spoken answer. */
  const ask = async (query: string, spoken: boolean) => {
    let answer = "";
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setIsLoading(true);
    setIsListening(false);

    try {
      const res = await fetch(`${API}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query, mode, deep: mode === "coding", thread_id: threadIdRef.current, voice_mode: spoken,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        const reason = body?.error?.message ?? body?.detail;
        const content = typeof reason === "string" ? reason : `AJ returned an error (${res.status}).`;
        setMessages((prev) => [...prev, { role: "assistant", content }]);
        return;
      }
      if (!res.body) throw new Error("No response body");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let done = false, buf = "", assistantMsg = "";
      setMessages((prev) => [...prev, { role: "assistant", content: "" }]);

      while (!done) {
        const { value, done: doneReading } = await reader.read();
        done = doneReading;
        if (value) {
          buf += decoder.decode(value, { stream: true });
          const evs = buf.split(/\r?\n\r?\n/);
          buf = evs.pop() || "";
          for (const ev of evs) {
            if (!ev.trim()) continue;
            let eType = "message"; const dLines: string[] = [];
            for (const line of ev.split(/\r?\n/)) {
              if (line.startsWith("event: ")) eType = line.slice(7).trim();
              else if (line.startsWith("data: ")) dLines.push(line.slice(6));
            }
            const data = dLines.join("\n");
            if (data === "[DONE]" || eType === "done") { done = true; continue; }
            if (eType === "thread_id") { threadIdRef.current = data; continue; }
            if (eType === "error") {
              let reason = "AJ could not complete the request.";
              try { reason = JSON.parse(data).message ?? reason; } catch { /* keep default */ }
              setMessages((prev) => [...prev, { role: "assistant", content: `⚠️ ${reason}` }]);
              continue;
            }
            if (eType === "message") {
              assistantMsg += data;
              // Clean up thinking tags for the UI
              const clean = assistantMsg
                .replace(/<think>[\s\S]*?<\/think>/g, "")
                .replace(/<think>[\s\S]*/g, "")
                .trim();
              answer = clean;
              setMessages((prev) => [...prev.slice(0, -1), { role: "assistant", content: clean || "Thinking..." }]);
            }
          }
        }
      }
    } catch {
      setMessages((prev) => [...prev, { role: "assistant", content: "Error connecting to AJ." }]);
    } finally {
      setIsLoading(false);
    }
    if (spoken) speak(answer);
  };

  // ── Microphone Button ────────────────────────────────────────────────────────
  const say = (content: string) => setMessages((prev) => [...prev, { role: "assistant", content }]);

  const transcribeAndAsk = async (recording: Blob) => {
    setVoice("transcribing");
    let text = "";
    try {
      const form = new FormData();
      form.append("audio", recording, "recording");
      const res = await fetch(`${API}/api/voice/transcribe`, { method: "POST", body: form });
      const body = await res.json().catch(() => null);
      if (!res.ok) {
        const reason = body?.error?.message ?? body?.detail;
        say(typeof reason === "string" ? reason : "AJ couldn't understand that recording.");
        return;
      }
      text = (body?.text ?? "").trim();
    } catch {
      say("Error connecting to AJ.");
      return;
    } finally {
      setVoice("idle");
    }
    if (text) await ask(text, true);
    else say("I didn't catch that. Try again, or raise the microphone level in System Settings → Sound → Input.");
  };

  const toggleMicrophone = async () => {
    if (voice === "recording") { stopRecordingRef.current?.(); return; }
    if (voice !== "idle" || isLoading) return;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel(); // or AJ records itself
    setVoice("starting");

    let stream: MediaStream | undefined;
    let meter: AudioContext | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const microphone = stream;
      const context = new AudioContext();
      meter = context;
      const analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      context.createMediaStreamSource(microphone).connect(analyser);
      const samples = new Float32Array(analyser.fftSize);

      const recorder = new MediaRecorder(microphone, { audioBitsPerSecond: 32000 });
      const chunks: Blob[] = [];
      const startedAt = Date.now();
      let loudest = 0, lastHeardAt = 0;
      // "Loud" is judged against the loudest sound so far, so a quiet microphone works too.
      const timer = setInterval(() => {
        analyser.getFloatTimeDomainData(samples);
        const level = Math.sqrt(samples.reduce((sum, s) => sum + s * s, 0) / samples.length);
        const now = Date.now();
        loudest = Math.max(loudest, level);
        if (level > 0.005 && level > loudest * 0.2) lastHeardAt = now;
        const quietFor = now - (lastHeardAt || startedAt);
        if (quietFor > (lastHeardAt ? PAUSE_MS : NO_SPEECH_MS) || now - startedAt > MAX_RECORDING_MS) stop();
      }, 100);
      const stop = () => { if (recorder.state !== "inactive") recorder.stop(); };

      recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = () => {
        clearInterval(timer);
        stopRecordingRef.current = null;
        microphone.getTracks().forEach((track) => track.stop()); // turns the mic light off
        void context.close();
        void transcribeAndAsk(new Blob(chunks, { type: recorder.mimeType }));
      };
      stopRecordingRef.current = stop;
      recorder.start();
      setVoice("recording");
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      void meter?.close();
      setVoice("idle");
      say(microphoneError(error));
    }
  };

  const listening = isListening || voice === "recording";
  const closeWindow = () => {
    // Hide Tauri window using Rust API (optional if you want to add tauri invoke)
    // For now, Esc key is handled globally or by Tauri decorations=false
  };

  return (
    // Transparent wrapper for the frameless desktop window
    <div className="w-screen h-screen p-4 flex flex-col bg-transparent overflow-hidden selection:bg-blue-500/30 font-sans">
      
      {/* Glassmorphism HUD Container */}
      <div className="flex-1 flex flex-col bg-black/60 backdrop-blur-2xl border border-white/10 rounded-2xl shadow-2xl overflow-hidden relative">
        
        {/* Header (Drag region) */}
        <div className="h-12 flex items-center justify-between px-4 border-b border-white/5 shrink-0 bg-white/5 cursor-default select-none">
          <div className="flex items-center gap-2 pointer-events-none">
            <div className={`w-2 h-2 rounded-full ${listening ? 'bg-red-500 animate-pulse' : 'bg-blue-500'}`} />
            <span className="text-xs font-semibold text-white/80 tracking-wider">AJ</span>
          </div>
          
          {/* Mode Selector */}
          <div className="flex items-center gap-1 bg-black/40 p-1 rounded-lg">
            {[
              { id: "auto",   icon: Brain, color: "text-blue-400" },
              { id: "coding", icon: Code,  color: "text-green-400" },
              { id: "autonomous", icon: Zap, color: "text-purple-400" },
            ].map(({ id, icon: Icon, color }) => (
              <button key={id} onClick={() => setMode(id)}
                title={id}
                className={`p-1.5 rounded-md transition-colors ${mode === id ? `bg-white/10 ${color}` : "text-white/40 hover:text-white/80"}`}>
                <Icon size={14} />
              </button>
            ))}
          </div>
        </div>

        {/* Chat Area */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center opacity-50 mt-10">
              <Bot size={40} className="mb-3 text-white/40" />
              <h2 className="text-lg font-medium text-white/80">Hi, I&apos;m AJ.</h2>
              <p className="text-xs text-white/40 mt-1">Click the microphone to talk, or type below.</p>
            </div>
          ) : (
            messages.map((msg, i) => (
              <div key={i} className={`flex gap-3 ${msg.role === "assistant" ? "" : "justify-end"}`}>
                {msg.role === "assistant" && (
                  <div className="w-6 h-6 rounded-full bg-blue-500/20 flex items-center justify-center shrink-0 mt-0.5">
                    <Bot size={12} className="text-blue-400" />
                  </div>
                )}
                <div className={`text-sm max-w-[85%] ${msg.role === "user" ? "bg-white/10 text-white/90 px-4 py-2 rounded-2xl rounded-tr-sm" : "text-white/80 leading-relaxed"}`}>
                  {msg.role === "user" ? (
                    msg.content
                  ) : (
                    <AssistantMarkdown content={msg.content} />
                  )}
                </div>
              </div>
            ))
          )}
          {isLoading && (
            <div className="flex gap-3 animate-pulse">
              <div className="w-6 h-6 rounded-full bg-blue-500/20 flex items-center justify-center"><Bot size={12} className="text-blue-400" /></div>
              <div className="h-6 flex items-center text-xs text-white/40">Thinking...</div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        {/* Input Bar */}
        <div className="p-3 bg-black/40 border-t border-white/5 shrink-0">
          <form onSubmit={sendMessage} className={`relative flex items-center bg-white/5 border ${listening ? 'border-blue-500/50' : 'border-white/10'} rounded-xl transition-colors`}>
            
            {/* Microphone: click to talk. Also glows when "Hey AJ" is heard. */}
            <button type="button" onClick={toggleMicrophone}
              disabled={isLoading || voice === "starting" || voice === "transcribing"}
              aria-label={voice === "recording" ? "Stop recording" : "Talk to AJ"}
              title={voice === "recording" ? "Stop recording" : "Talk to AJ"}
              className={`absolute left-1.5 p-2 rounded-lg transition-colors disabled:opacity-40 ${listening ? 'text-red-400 animate-pulse' : 'text-white/60 hover:text-white hover:bg-white/10'}`}>
              <Mic size={16} />
            </button>

            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
                if (e.key === "Escape") closeWindow();
              }}
              placeholder={{
                idle: "Ask AJ...", starting: "Starting the microphone...",
                recording: "Listening... pause when you're done", transcribing: "Writing down what you said...",
              }[voice]}
              className="w-full bg-transparent text-white/90 pl-11 pr-10 py-3 resize-none outline-none text-sm placeholder-white/30 h-[44px]"
              disabled={isLoading || voice !== "idle"}
              autoFocus
            />

            <button type="submit" disabled={isLoading || voice !== "idle" || !input.trim()}
              className="absolute right-2 p-1.5 bg-white/10 text-white/90 hover:bg-white/20 disabled:opacity-30 rounded-lg transition-colors">
              <Send size={14} />
            </button>
          </form>
        </div>

      </div>
    </div>
  );
}
