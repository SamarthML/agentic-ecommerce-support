import { api, element } from "/static/common.js";

const EXAMPLES = [
  "Where is order 1042?",
  "Can I return shoes after 20 days?",
  "I want a refund for order 1042",
  "Let me talk to a person",
];
const LABELS = {
  waiting_for_approval: "Waiting for approval",
  needs_person: "Needs a person",
  try_later: "Try again later",
};
const POLL_MS = 5000;

const picker = document.getElementById("customer");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const examples = document.getElementById("examples");
const form = document.getElementById("composer");
const input = document.getElementById("message");
const sendButton = document.getElementById("send");
const newChatButton = document.getElementById("new-chat");

// The server decides who may read a chat. This ID only lets a reload find it again.
let threadId = sessionStorage.getItem("thread");
let busy = false;
let pollTimer = null;

function setThread(id) {
  threadId = id;
  if (id) sessionStorage.setItem("thread", id);
  else sessionStorage.removeItem("thread");
}

function setBusy(value) {
  busy = value;
  const signedIn = picker.value !== "";
  input.disabled = !signedIn;
  sendButton.disabled = value || !signedIn;
  picker.disabled = value;
  newChatButton.disabled = value || !signedIn;
  for (const button of examples.children) button.disabled = value || !signedIn;
}

function addMessage({ role, content, status, sources = [] }) {
  const row = element("li", `message ${role}`);
  row.append(element("span", "visually-hidden", role === "user" ? "You:" : "Support:"));
  if (LABELS[status]) row.append(element("span", `label ${status}`, LABELS[status]));
  row.append(element("p", "text", content));
  if (sources.length > 0) {
    const list = element("p", "sources", "Source: ");
    list.append(...sources.map((s) => element("span", "source", `${s.source} · ${s.heading}`)));
    row.append(list);
  }
  messages.append(row);
  row.scrollIntoView({ block: "end" });
  return row;
}

function showError(error) {
  addMessage({ role: "error", content: error.message });
}

function startNewChat() {
  clearTimeout(pollTimer);
  setThread(null);
  messages.replaceChildren();
  welcome.hidden = false;
  setBusy(false);
  input.focus();
}

// While a refund waits, look for the decision and then show the whole saved chat.
function pollForDecision() {
  clearTimeout(pollTimer);
  const watched = threadId;
  pollTimer = setTimeout(async () => {
    try {
      const chat = await api(`/chat/${watched}`);
      if (watched !== threadId) return;
      if (chat.waiting) pollForDecision();
      else showHistory(chat);
    } catch (error) {
      if (watched !== threadId) return;
      if (error.status === 0) pollForDecision(); // the server may come back
      else showError(error);
    }
  }, POLL_MS);
}

function showHistory(chat) {
  messages.replaceChildren();
  chat.messages.forEach(addMessage);
  welcome.hidden = chat.messages.length > 0;
  if (chat.waiting) pollForDecision();
}

async function send(text) {
  if (busy || !text.trim()) return;
  setBusy(true);
  welcome.hidden = true;
  addMessage({ role: "user", content: text });
  input.value = "";
  const typing = addMessage({ role: "assistant", content: "Thinking. This can take a few seconds…" });
  typing.classList.add("typing");
  try {
    const body = { message: text };
    if (threadId) body.thread_id = threadId;
    const reply = await api("/chat", { method: "POST", body });
    setThread(reply.thread_id);
    typing.remove();
    addMessage({ role: "assistant", content: reply.reply, status: reply.status, sources: reply.sources });
    if (reply.status === "waiting_for_approval") pollForDecision();
  } catch (error) {
    typing.remove();
    showError(error);
    input.value = text; // nothing typed is lost
  }
  setBusy(false);
  input.focus();
}

async function start() {
  for (const text of EXAMPLES) {
    const button = element("button", "example", text);
    button.type = "button";
    button.addEventListener("click", () => send(text));
    examples.append(button);
  }
  setBusy(false);
  try {
    for (const customer of await api("/customers")) {
      const option = element("option", "", customer.name);
      option.value = customer.id;
      picker.append(option);
    }
    const session = await api("/session").catch((error) => {
      if (error.status === 401) return null; // nobody is signed in yet
      throw error;
    });
    if (session) {
      picker.value = String(session.customer_id);
      if (threadId) showHistory(await api(`/chat/${threadId}`));
    }
  } catch (error) {
    if (error.status === 404) setThread(null); // the demo data was reset
    else showError(error);
  }
  setBusy(false);
}

picker.addEventListener("change", async () => {
  setBusy(true);
  try {
    await api("/session", { method: "POST", body: { customer_id: Number(picker.value) } });
    startNewChat();
  } catch (error) {
    picker.value = "";
    setBusy(false);
    showError(error);
  }
});
newChatButton.addEventListener("click", startNewChat);
form.addEventListener("submit", (event) => {
  event.preventDefault();
  send(input.value);
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send(input.value);
  }
});

start();
