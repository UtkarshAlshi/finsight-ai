"use client";

import { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import {
  Send,
  Loader2,
  AlertCircle,
  Square,
  ShieldCheck,
  ShieldAlert,
  Zap,
} from "lucide-react";
import { streamQuery, type Citation } from "@/lib/api";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  grounded?: boolean;
  cached?: boolean;
  latency_ms?: number;
}

const EXAMPLES = [
  "What were Apple's total net sales in fiscal 2025?",
  "Summarise the main risk factors in Microsoft's latest 10-K",
  "What is the revenue outlook for AAPL?",
];

function newId(): string {
  // crypto.randomUUID is only available in secure contexts (https / localhost).
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function Citations({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null;
  return (
    <details className="mt-3 text-xs text-gray-600">
      <summary className="cursor-pointer select-none font-medium text-gray-500">
        Sources ({citations.length})
      </summary>
      <ul className="mt-2 space-y-2">
        {citations.map((c, i) => (
          <li key={`${c.accession_number}-${i}`} className="border-l-2 border-blue-200 pl-2">
            <span className="font-semibold">{c.ticker}</span> · {c.section} · {c.filing_date}
            {c.accession_number && (
              <span className="text-gray-400"> · {c.accession_number}</span>
            )}
            <p className="mt-0.5 text-gray-500 line-clamp-3">{c.excerpt}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

export default function ChatInterface() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const sessionId = useRef<string>("");

  useEffect(() => {
    sessionId.current = newId();
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, progress]);

  const updateMessage = (id: string, patch: Partial<Message>) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));

  const sendMessage = async () => {
    const question = input.trim();
    if (!question || loading) return;

    const assistantId = newId();
    setMessages((prev) => [
      ...prev,
      { id: newId(), role: "user", content: question },
      { id: assistantId, role: "assistant", content: "" },
    ]);
    setInput("");
    setError(null);
    setLoading(true);
    setProgress("Starting…");

    const controller = new AbortController();
    abortRef.current = controller;
    const start = Date.now();
    let accumulated = "";

    try {
      for await (const event of streamQuery(question, sessionId.current, controller.signal)) {
        if (event.type === "progress") {
          setProgress(event.label);
        } else if (event.type === "token") {
          setProgress(null);
          accumulated += event.token;
          updateMessage(assistantId, { content: accumulated });
        } else if (event.type === "done") {
          updateMessage(assistantId, {
            citations: event.citations,
            grounded: event.grounded,
            cached: event.cached,
            latency_ms: Date.now() - start,
          });
        }
      }
    } catch (err) {
      if (controller.signal.aborted) {
        updateMessage(assistantId, { content: accumulated || "_Cancelled._" });
      } else {
        setError(err instanceof Error ? err.message : "An error occurred");
        setMessages((prev) => prev.filter((m) => m.id !== assistantId));
      }
    } finally {
      setLoading(false);
      setProgress(null);
      abortRef.current = null;
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void sendMessage();
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Message list */}
      <div className="flex-1 overflow-y-auto px-4 py-6 space-y-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-400 mt-20">
            <p className="text-xl font-semibold text-gray-600">FinSight AI</p>
            <p className="mt-2 text-sm">
              Ask about the SEC filings in the knowledge base — revenue, risk factors,
              segment performance, outlook.
            </p>
            <div className="mt-6 grid grid-cols-1 gap-2 max-w-sm mx-auto">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  onClick={() => setInput(q)}
                  className="text-left px-3 py-2 rounded-lg border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 transition-colors"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            <div
              className={`max-w-2xl rounded-2xl px-4 py-3 ${
                msg.role === "user"
                  ? "bg-blue-600 text-white"
                  : "bg-white border border-gray-200 text-gray-800"
              }`}
            >
              {msg.role === "assistant" ? (
                <>
                  {/* react-markdown v9 removed the className prop: style a wrapper instead */}
                  <div className="prose prose-sm max-w-none">
                    <ReactMarkdown>{msg.content || "…"}</ReactMarkdown>
                  </div>
                  {msg.citations && <Citations citations={msg.citations} />}
                  {msg.latency_ms !== undefined && (
                    <p className="flex items-center gap-3 text-xs text-gray-400 mt-2">
                      {msg.grounded ? (
                        <span className="flex items-center gap-1 text-green-600">
                          <ShieldCheck size={12} /> Verified against sources
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 text-amber-600">
                          <ShieldAlert size={12} /> Not fully verified
                        </span>
                      )}
                      {msg.cached && (
                        <span className="flex items-center gap-1">
                          <Zap size={12} /> Cached
                        </span>
                      )}
                      <span>{(msg.latency_ms / 1000).toFixed(1)}s</span>
                    </p>
                  )}
                </>
              ) : (
                <p className="text-sm whitespace-pre-wrap">{msg.content}</p>
              )}
            </div>
          </div>
        ))}

        {progress && (
          <div className="flex items-center gap-2 text-xs text-gray-500 px-1">
            <Loader2 size={14} className="animate-spin" />
            {progress}
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="flex items-center gap-2 text-red-600 text-sm px-4 py-2 bg-red-50 rounded-lg"
          >
            <AlertCircle size={16} />
            {error}
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="border-t border-gray-200 px-4 py-3 bg-white">
        <div className="flex items-end gap-2 max-w-3xl mx-auto">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a financial question…"
            aria-label="Question"
            rows={1}
            maxLength={2000}
            disabled={loading}
            className="flex-1 resize-none rounded-xl border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
          />
          {loading ? (
            <button
              onClick={() => abortRef.current?.abort()}
              className="p-2 rounded-xl bg-gray-600 text-white hover:bg-gray-700 transition-colors"
              aria-label="Stop"
            >
              <Square size={18} />
            </button>
          ) : (
            <button
              onClick={() => void sendMessage()}
              disabled={!input.trim()}
              className="p-2 rounded-xl bg-blue-600 text-white hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              aria-label="Send"
            >
              <Send size={18} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
