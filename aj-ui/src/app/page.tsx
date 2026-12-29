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

  // ── Wake Word Polling ────────────────────────────────────────────────────────
  useEffect(() => {
    let inFlight = false;
    let resetTimer: ReturnType<typeof setTimeout> | undefined;
    const pollWake = async () => {
      if (inFlight) return; // don't stack requests when the backend is slow
      inFlight = true;
      try {
        const res = await fetch("http://127.0.0.1:8010/api/voice/status");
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
  const sendMessage = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!input.trim() || isLoading) return;

    const query = input.trim();
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setIsLoading(true);
    setIsListening(false);

    try {
      const res = await fetch("http://127.0.0.1:8010/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query, mode, deep: mode === "coding", thread_id: threadIdRef.current,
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
  };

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
            <div className={`w-2 h-2 rounded-full ${isListening ? 'bg-red-500 animate-pulse' : 'bg-blue-500'}`} />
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
              <h2 className="text-lg font-medium text-white/80">I&apos;m listening.</h2>
              <p className="text-xs text-white/40 mt-1">Say &quot;Hey AJ&quot; or type below.</p>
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
          <form onSubmit={sendMessage} className={`relative flex items-center bg-white/5 border ${isListening ? 'border-blue-500/50' : 'border-white/10'} rounded-xl transition-colors`}>
            
            {/* Mic Icon (glows when wake word triggered) */}
            <div className={`absolute left-3 transition-colors ${isListening ? 'text-red-400 animate-pulse' : 'text-white/30'}`}>
              <Mic size={16} />
            </div>

            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
                if (e.key === "Escape") closeWindow();
              }}
              placeholder="Ask AJ..."
              className="w-full bg-transparent text-white/90 pl-10 pr-10 py-3 resize-none outline-none text-sm placeholder-white/30 h-[44px]"
              disabled={isLoading}
              autoFocus
            />

            <button type="submit" disabled={isLoading || !input.trim()}
              className="absolute right-2 p-1.5 bg-white/10 text-white/90 hover:bg-white/20 disabled:opacity-30 rounded-lg transition-colors">
              <Send size={14} />
            </button>
          </form>
        </div>

      </div>
    </div>
  );
}
