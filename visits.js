export default async function handler(request, response) {
  const shouldIncrement = request.query.increment === '1';
  const endpoint = shouldIncrement
    ? 'https://api.counterapi.dev/v1/themogs/visits/up'
    : 'https://api.counterapi.dev/v1/themogs/visits/';

  try {
    const counterResponse = await fetch(endpoint);
    const data = await counterResponse.json();
    response.status(counterResponse.status).json(data);
  } catch (error) {
    response.status(502).json({ error: 'Visitor counter unavailable' });
  }
}
