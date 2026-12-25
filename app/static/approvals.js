import { api, element } from "/static/common.js";

const signIn = document.getElementById("sign-in");
const panel = document.getElementById("panel");
const tokenInput = document.getElementById("token");
const nameInput = document.getElementById("name");
const list = document.getElementById("requests");
const notice = document.getElementById("notice");

// Kept in memory only, so closing or reloading the page forgets it.
let token = "";
let staffName = "";

const asAdmin = () => ({ Authorization: `Bearer ${token}` });
const money = (cents) => `$${(cents / 100).toFixed(2)}`;

function requestCard(request) {
  const card = element("li", "card");
  card.append(
    element("h2", "", `Refund ${request.request_id}: ${money(request.amount_cents)}`),
    element("p", "details", `Order ${request.order_id} · Customer ${request.customer_id} · `
      + new Date(request.created_at).toLocaleString()),
    element("p", "quote", request.reason),
  );
  const actions = element("div", "actions");
  for (const [decision, label] of [["approved", "Approve"], ["rejected", "Reject"]]) {
    const button = element("button", decision, label);
    button.type = "button";
    button.addEventListener("click", () => decide(request, decision, actions));
    actions.append(button);
  }
  card.append(actions);
  return card;
}

async function load() {
  const requests = await api("/approvals", { headers: asAdmin() });
  list.replaceChildren(...requests.map(requestCard));
  if (requests.length === 0) list.append(element("li", "empty", "No refunds are waiting."));
}

async function decide(request, decision, actions) {
  for (const button of actions.children) button.disabled = true;
  try {
    const result = await api(`/approvals/${encodeURIComponent(request.thread_id)}`, {
      method: "POST",
      headers: asAdmin(),
      body: { request_id: request.request_id, decision, decided_by: staffName },
    });
    notice.textContent = `Refund ${result.request_id} is ${result.status} by ${result.decided_by}. `
      + "No money was moved: this is a demo.";
    await load();
  } catch (error) {
    notice.textContent = error.message;
    for (const button of actions.children) button.disabled = false;
  }
}

async function refresh() {
  notice.textContent = "";
  try {
    await load();
  } catch (error) {
    notice.textContent = error.message;
  }
}

signIn.addEventListener("submit", async (event) => {
  event.preventDefault();
  token = tokenInput.value.trim();
  staffName = nameInput.value.trim();
  if (!token || !staffName) {
    notice.textContent = "Please enter your name and the admin token.";
    return;
  }
  // Header values can only hold plain characters, and the token has no others.
  if (/[^\x21-\x7e]/.test(token)) {
    notice.textContent = "The admin token is missing or wrong.";
    return;
  }
  await refresh();
  if (notice.textContent) return;
  tokenInput.value = "";
  signIn.hidden = true;
  panel.hidden = false;
});
document.getElementById("refresh").addEventListener("click", refresh);
