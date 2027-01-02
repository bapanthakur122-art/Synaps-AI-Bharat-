document.querySelector('button[type="submit"]').addEventListener('click', async () => {
  const output = document.getElementById('response');
  const prompt = document.getElementById('userInput').value.trim();
  if (!prompt) {
    output.textContent = 'Type a question first.';
    return;
  }
  try {
    const res = await fetch('https://synaps-ai-bharat-production.up.railway.app/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt}),
    });
    if (!res.ok) throw new Error(`Request failed (${res.status})`);
    const data = await res.json();
    output.textContent = data.response;
  } catch (error) {
    output.textContent = error.message;
  }
});
