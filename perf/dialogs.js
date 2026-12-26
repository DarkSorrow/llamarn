// Whole conversations as an assistant app has them: an agent with tools, a long chat, an interpreter and
// photos with text. The example app runs this with the Phone Dialogs button, and cpp/tests/test-js-perf.cpp on a
// Mac. Plain JavaScript without imports, as cases.js. All names and data are made up.

// The days by name and date: a small model cannot work out "tomorrow" or "on Sunday" from today's date.
const DAYS = 'Friday 2026-12-25 (today), Saturday 2026-12-26 (tomorrow), Sunday 2026-12-27, Monday 2026-12-28, ' +
  'Tuesday 2026-12-29, Wednesday 2026-12-30, Thursday 2026-12-31';
const AGENT = `You are the assistant of a small company's app. Dates: ${DAYS}.
Use a tool when the answer is in the company's data, and never guess such data. If a tool returns an error, say so.
Answer in one or two short sentences, in the user's language.`;

const text = (description) => ({ type: 'string', description });
const tool = (name, description, properties, required) => ({
  type: 'function', function: { name, description, parameters: { type: 'object', properties, required } },
});
// Tools of the app's own API and, with two underscores, of MCP servers, which describe theirs at more length.
const TOOLS = [
  tool('get_order', 'Get one order by its number: status, customer, carrier and delivery date.', { order_id: { type: 'integer', description: 'The order number' } }, ['order_id']),
  tool('get_customer', 'Get one customer by ID: name, phone, email and address.', { customer_id: { type: 'integer', description: 'The customer ID' } }, ['customer_id']),
  tool('search_customers', 'Search customers by name, city or email.', { query: text('Words to search for'), limit: { type: 'integer', description: 'Most results to return' } }, ['query']),
  tool('list_invoices', 'List the invoices of a customer with their amount and status.', { customer_id: { type: 'integer', description: 'The customer ID' }, status: { type: 'string', enum: ['any', 'paid', 'unpaid'], description: 'Filter by status' } }, ['customer_id']),
  tool('create_task', 'Create a task for the user.', { title: text('What to do'), due: text('Date and time, ISO 8601, for example 2026-01-31T09:00'), priority: { type: 'string', enum: ['low', 'normal', 'high'] } }, ['title', 'due']),
  tool('calendar__create_event', 'Creates an event in the primary calendar of the connected account. Times are in the time zone of the user. Returns the ID of the event.', {
    summary: text('Title of the event'), start: text('Start, ISO 8601'), end: text('End, ISO 8601'),
    attendees: { type: 'array', description: 'People to invite', items: { type: 'object', properties: { email: text('Email address'), optional: { type: 'boolean' } }, required: ['email'] } },
  }, ['summary', 'start', 'end']),
  tool('weather__get_forecast', 'Returns the weather forecast for a place for up to seven days. Use it for questions about rain, temperature or wind.', { place: text('City and country'), days: { type: 'integer', minimum: 1, maximum: 7 } }, ['place']),
  tool('docs__search', 'Searches the text of the documents in the connected workspace and returns the best matching passages with their source.', { query: text('Search words'), top_k: { type: 'integer', minimum: 1, maximum: 10 } }, ['query']),
];
const INVOICES = Array.from({ length: 14 }, (_, i) => ({
  invoice_id: 2024 + i, customer_id: 88, issued: `2026-${String((i % 12) + 1).padStart(2, '0')}-03`,
  amount_eur: 120 + ((i * 37) % 90), status: i === 9 ? 'unpaid' : 'paid', reference: `PO-${7100 + i * 13}`,
}));
const RESULTS = {
  get_order: ({ order_id }) => (Number(order_id) === 4512
    ? { order_id: 4512, status: 'in transit', customer_id: 88, carrier: 'NordPost', expected_delivery: '2026-12-28', items: [{ sku: 'LMP-20', name: 'Desk lamp', quantity: 2 }] }
    : { error: `Order ${order_id} not found` }),
  get_customer: ({ customer_id }) => (Number(customer_id) === 88
    ? { customer_id: 88, name: 'Clara Moreau', phone: '+33 4 55 01 42 88', email: 'clara@example.com', city: 'Lyon' }
    : { error: `Customer ${customer_id} not found` }),
  list_invoices: ({ status }) => ({ invoices: INVOICES.filter((invoice) => status !== 'paid' && status !== 'unpaid' ? true : invoice.status === status) }),
  create_task: (task) => {
    const due = wordsToDate(String(task.due));
    return due ? { task_id: 301, created: true, ...task, due } : { error: 'due: write it like "Monday 09:00"' };
  },
  weather__get_forecast: ({ place }) => ({ place, days: [{ date: '2026-12-26', condition: 'rain', min_c: 4, max_c: 8, rain_mm: 12 }] }),
};
// call: the tool that has to be called, args: what must be in its arguments, says: what the answer must hold.
const AGENT_TURNS = [
  { ask: 'Where is my order 4512?', call: 'get_order', args: /4512/, says: /transit|28/ },
  { ask: 'What is the phone number of that customer?', call: 'get_customer', args: /88/, says: /55 ?01 ?42 ?88/ },
  { ask: 'Create a task to call her tomorrow at 10.', call: 'create_task', args: /2026-12-26T10/, says: /./ },
  { ask: 'Which of her invoices is unpaid?', call: 'list_invoices', args: /88/, says: /2033/ },
  { ask: 'And where is order 9999?', call: 'get_order', args: /9999/, says: /not|n't|error|unable|no /i },
  { ask: 'Will it rain in Lyon tomorrow?', call: 'weather__get_forecast', args: /Lyon/i, says: /rain|yes|pleu|pluv|pluie/i },
  { ask: 'Thanks. What does "in transit" mean?', call: null, says: /way|mov|transport|ship|deliver|carrier/i },
];
const CHAT_TURNS = [
  { ask: 'Hi, my name is Omar and I am planning five days in Lisbon with my two children.', says: /./ },
  { ask: 'Which month has good weather and few tourists?', says: /./ },
  { ask: 'Name three things the children would enjoy there.', says: /./ },
  { ask: 'What is my name, and where am I going?', says: /Omar[^]*Lisbon|Lisbon[^]*Omar/i },
  { ask: 'What local dish should we try first?', says: /./ },
  { ask: 'Is the city easy to visit with a stroller?', says: /./ },
  { ask: 'Give me a packing list of six things.', says: /./ },
  { ask: 'How do I say "thank you" in Portuguese?', says: /obrigad/i },
  { ask: 'And "where is the train station"?', says: /esta[cç][aã]o|onde/i },
  { ask: 'Suggest a day trip by train.', says: /./ },
  { ask: 'How many children did I say I have?', says: /two|2/i },
];
// How much a model is kept from repeating itself. In a long chat a small one starts to copy its old answers. In a
// tool call or a translation it has to repeat: names, numbers and dates come out wrong when that is punished.
const CHAT = { repeat_penalty: 1.15, repeat_last_n: 512, presence_penalty: 0.1 };
const EXACT = { repeat_penalty: 1 };

// The model repeats the user's words for a date, and the app works out the day.
const WORD_TOOLS = JSON.parse(JSON.stringify(TOOLS));
WORD_TOOLS.find((one) => one.function.name === 'create_task').function.parameters.properties.due.description =
  'When, as the user said it: "today 18:00", "tomorrow 10:00", "Monday 09:00" or a date like "2026-01-31 09:00"';
const DAY_NAMES = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday'];
const TODAY = Date.UTC(2026, 11, 25); // a Friday
const wordsToDate = (words) => {
  const [, hour, minute] = /(\d{1,2}):(\d{2})/.exec(words) || [];
  let day = (/\d{4}-\d{2}-\d{2}/.exec(words) || [])[0];
  if (!day) {
    const name = DAY_NAMES.findIndex((one) => words.toLowerCase().includes(one));
    const ahead = /tomorrow/i.test(words) ? 1 : /today|tonight/i.test(words) ? 0 : name >= 0 ? (name + 7 - 5) % 7 || 7 : null;
    if (ahead !== null) day = new Date(TODAY + ahead * 86400000).toISOString().slice(0, 10);
  }
  return day && hour ? `${day}T${hour.padStart(2, '0')}:${minute}` : null;
};

// Without the last line a very small model asks for a number the user has just given, and then repeats that question for
// the rest of the chat.
const CLEAR_AGENT = `${AGENT}
When the user names an order or customer number, call the tool with it at once. Never ask for something that is already in the chat. Make only the calls the user asked for.`;

// One long conversation with everything in it, twice: with the settings an app started with, and with the ones that
// measured best. window: n_ctx. cut: how the app makes room when the chat is full.
const LONG_TALKS = {
  // The model maker's values for chats, a mild penalty for tools. The app forgets that tools take room too.
  before: { window: 4096, cut: 'a bit each turn', system: AGENT, tools: TOOLS, settings: { temperature: 1, top_p: 1, top_k: 20, min_p: 0, repeat_penalty: 1.1, repeat_last_n: 32, presence_penalty: 0, seed: 1 } },
  after: { window: 8192, cut: 'a lot at once', system: CLEAR_AGENT, tools: WORD_TOOLS, settings: { temperature: 0.2, top_p: 0.8, top_k: 20, min_p: 0, repeat_penalty: 1.05, repeat_last_n: 64, presence_penalty: 0, seed: 1 } },
};
// The same, but the chat starts with few tools and the model loads another one by its name when it needs it. The prompt is
// shorter, and every load changes it at the front, so all of it is read again.
const FIRST_TOOLS = ['get_order', 'get_customer', 'list_invoices'];
const LOAD_TOOL = tool('load_tool', 'Loads one more tool by its exact name from the menu in your instructions. Then call that tool.', { name: text('Exact name from the menu') }, ['name']);
LONG_TALKS['after-load'] = {
  ...LONG_TALKS.after, tools: [...WORD_TOOLS.filter((one) => FIRST_TOOLS.includes(one.function.name)), LOAD_TOOL],
  system: `${CLEAR_AGENT}\nFor anything else, load a tool from this menu with load_tool, then call it:\n` +
    WORD_TOOLS.filter((one) => !FIRST_TOOLS.includes(one.function.name)).map(({ function: { name, description } }) => `- ${name}: ${description.split('.')[0]}`).join('\n'),
};
// The same with a photo from the camera in the middle, for the memory it takes. Needs the image part.
const PHOTO_AFTER = 8; // questions
const PHOTO_TURN = { ask: 'This sign hangs at the bakery next door. On which days is it closed?', photo: 'sign_fr_12mp', says: /(sunday|dimanche)[^]*(monday|lundi)/i };
LONG_TALKS.photo = { ...LONG_TALKS.after, photo: true };
const REPLY_ROOM = 1024;
// Without call: any way to the answer is fine.
const TALK_TURNS = [
  { ask: 'Hi! I am Omar and I run a small lamp shop in Lyon.', call: null, says: /./ },
  { ask: 'Where is my order 4512?', call: 'get_order', args: /4512/, says: /transit|28/ },
  { ask: 'Which customer is it for, and what is the phone number?', call: 'get_customer', args: /88/, says: /55 ?01 ?42 ?88/ },
  { ask: 'Create a task to call her on Monday at 9.', call: 'create_task', args: /2026-12-28T0?9/, says: /./ },
  { ask: 'Does she have an unpaid invoice?', call: 'list_invoices', args: /88/, says: /2033|183/ },
  { ask: 'Write her a short, friendly message in French about that invoice.', says: /bonjour|cher|ch[eè]re|facture/i },
  { ask: 'Will it rain in Lyon tomorrow?', call: 'weather__get_forecast', args: /Lyon/i, says: /rain|yes|pleu|pluv|pluie/i },
  { ask: 'Give me three ideas to get more customers into my shop.', says: /./ },
  { ask: 'What is my name, and what does my shop sell?', says: /Omar[^]*lamp|lamp[^]*Omar/i },
  { ask: 'Where is order 9999?', call: 'get_order', args: /9999/, says: /not|n't|error|unable|no /i },
  { ask: 'List all invoices of customer 88, how many are there?', call: 'list_invoices', args: /88/, says: /14|fourteen/i },
  { ask: 'Create a task for Wednesday at 14:00: order new bulbs.', call: 'create_task', args: /2026-12-30T14/, says: /./ },
  { ask: 'Show me all invoices of customer 88 again. How much is invoice 2030?', says: /162/ },
  { ask: 'Explain in three sentences how a warm light helps to sell furniture.', says: /./ },
  { ask: 'Where is order 4512 now?', says: /transit|28/ },
  { ask: 'Which city is my shop in?', says: /Lyon/ },
  { ask: 'Thanks, that is all for today.', call: null, says: /./ },
];

const PHOTOS = {
  sign_fr_640: ['Boulangerie du Marché', 'Ouvert du mardi au samedi', 'de 7 h 30 à 19 h', 'Fermé le dimanche et le lundi', 'Commandes au 04 55 01 42 88'],
  sign_fr_1024: ['Boulangerie du Marché', 'Ouvert du mardi au samedi', 'de 7 h 30 à 19 h', 'Fermé le dimanche et le lundi', 'Commandes au 04 55 01 42 88'],
  menu_ja_640: ['本日のおすすめ', '焼き魚定食 950円', '鶏の唐揚げ 700円', '味噌汁 200円', '現金のみ'],
};
const NAMES = { fr: 'French', es: 'Spanish', de: 'German', ja: 'Japanese', en: 'English' };

const round = (value, digits = 2) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : null);
const letters = (value) => [...value.toLowerCase().normalize('NFKC').replace(/[^\p{L}\p{N}]+/gu, '')];

/** Share of the letters and digits that are right: 1 = all. */
function rightShare(found, wanted) {
  const [a, b] = [letters(wanted), letters(found)];
  let row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    row = next;
  }
  return round(Math.max(0, 1 - row[b.length] / a.length));
}

/**
 * @param photos  { name: path } of the pictures in PHOTOS
 * @param talk    true: only the long conversations, 'after' or another name: only that one, false: only the other dialogs
 * @param prefix  put before the names of the dialogs, for a second model
 * The other parameters are those of cases.js. Every dialog runs on the processor the library picks.
 */
module.exports = async function runDialogs({ initLlama, chat, speech, vision, photos, gpuLayers, cpuMs, freeMB, log, talk = false, prefix = '' }) {
  const layers = await gpuLayers();
  const rows = [];

  // Without n_batch and chunk_size: the library knows the best ones for each processor.
  const loadChat = (n_ctx, more = {}) => initLlama({
    model: chat, n_ctx, n_gpu_layers: layers, is_cpu_only: layers === 0, use_jinja: true,
    reasoning_format: 'auto', reasoning_budget: 0, parallel_tool_calls: false,
    ...(vision ? { mmproj: vision.mmproj, capabilities: ['vision-chat'] } : {}), ...more,
  });

  // temperature 0, so that two versions can be compared. The rest is what an app would send.
  const ask = async (model, messages, tools, repeat, max_tokens = 160, tool_choice = 'auto') => {
    if (tools === undefined) throw new Error('no tools given');
    const start = Date.now();
    let first = 0;
    const reply = await model.completion({
      messages, max_tokens, temperature: 0, top_k: 40, top_p: 0.85,
      ...repeat, ...(tools ? { tools, tool_choice } : {}),
    }, (chunk) => { if (chunk.content) first = first || Date.now() - start; });
    if (!reply.success) throw new Error(reply.error);
    const message = reply.choices[0].message;
    return {
      text: (message.content || '').trim(), calls: message.tool_calls || [], ms: Date.now() - start,
      first: first || Date.now() - start, read: reply.timings.prompt_n, prompt: reply.usage.prompt_tokens, end: reply.choices[0].finish_reason,
    };
  };

  /**
   * One question to an agent: tools run until it answers.
   * @param app  as a chat app keeps its history: no text beside a call, arguments written again, and after two notes about
   *             a repeated call one last reply without tools. `tools` then grows when the model loads one.
   */
  const agentTurn = async (model, messages, turn, tools, settings = EXACT, fit = (all) => all, max_tokens = 160, app = false) => {
    const start = Date.now();
    const row = { read_n: [], calls: [] };
    let [notes, last] = [0, false];
    for (let round_ = 0; round_ < (app ? 10 : 5); round_++) {
      const from = Date.now() - start;
      last = last || (app && (notes >= 2 || round_ === 9));
      const reply = await ask(model, fit(messages), tools, settings, max_tokens, last ? 'none' : 'auto');
      if (last) row.last_read_n = reply.read;
      row.read_n.push(reply.read);
      row.prompt_n = reply.prompt;
      if (reply.calls.length === 0) {
        if (app && !last && !reply.text && row.calls.length) {
          last = true;
          continue;
        }
        messages.push({ role: 'assistant', content: reply.text, ...(app ? { reasoning_content: '' } : {}) });
        row.first_word_s = round((from + reply.first) / 1000);
        row.text = reply.text;
        break;
      }
      const again = (words) => { try { return JSON.stringify(JSON.parse(words)); } catch (error) { return '{}'; } };
      messages.push(app
        ? { role: 'assistant', content: '', reasoning_content: '', tool_calls: reply.calls.map((one) => ({ id: one.id, type: 'function', function: { name: one.function.name, arguments: again(one.function.arguments) } })) }
        : { role: 'assistant', content: reply.text, tool_calls: reply.calls });
      for (const { id, function: { name, arguments: given } } of reply.calls) {
        let result;
        // A small model sometimes makes the same call again. It must not run twice, so the model gets this note.
        // Taking the tools away changes earlier words, and those would be read again.
        if (row.calls.includes(`${name} ${given}`)) {
          row.repeated = true;
          notes++;
          messages.push({ role: 'tool', tool_call_id: id, name, content: 'This call was already made. Its result is above. Answer the user with it now.' });
          continue;
        }
        try {
          if (app && name === 'load_tool') {
            const wanted = WORD_TOOLS.find((one) => one.function.name === JSON.parse(given).name);
            if (wanted && !tools.includes(wanted)) tools.push(wanted);
            row.calls.push(`${name} ${given}`);
            messages.push({ role: 'tool', tool_call_id: id, name, content: wanted ? `${wanted.function.name} is loaded. Call it now.` : 'Error: no such tool. Pick one exact name from the menu.' });
            continue;
          }
          if (app && !tools.some((one) => one.function.name === name)) throw new Error(`${name} is not loaded`);
          result = RESULTS[name] ? RESULTS[name](JSON.parse(given)) : { error: `${name} is not available` };
        } catch (error) {
          result = { error: `bad arguments: ${error.message}` };
        }
        row.calls.push(`${name} ${given}`);
        if (result.due) row.due = result.due;
        messages.push({ role: 'tool', tool_call_id: id, name, content: JSON.stringify(result) });
      }
    }
    row.all_s = round((Date.now() - start) / 1000);
    const called = turn.call ? row.calls.some((call) => call.startsWith(`${turn.call} `) && turn.args.test(call + (row.due || ''))) : turn.call === undefined || row.calls.length === 0;
    row.right = called && turn.says.test(row.text || '');
    return row;
  };

  /** Runs a dialog and adds what all have in common. */
  const dialog = async (title, load, play) => {
    if (typeof talk === 'string' ? title !== `talk-${talk}` : talk !== title.startsWith('talk-')) return;
    const name = prefix + title;
    const start = Date.now();
    const models = await load();
    const row = { case: name, backend: models[0].backend, load_s: round((Date.now() - start) / 1000, 1), turns: [] };
    const [cpu, from] = [await cpuMs(), Date.now()];
    await play((turn) => {
      row.turns.push(turn);
      log(`${name}: ${JSON.stringify(turn)}`);
    }, ...models);
    row.cpu_load = cpu === null ? null : round(((await cpuMs()) - cpu) / (Date.now() - from));
    row.cpu_s = cpu === null ? null : round(((await cpuMs()) - cpu) / 1000, 1); // the work of the cores, for the battery
    row.at = [from, Date.now()];
    row.free_mb = Math.round(await freeMB());
    const answers = row.turns.filter((turn) => 'right' in turn);
    row.score = `${answers.filter((turn) => turn.right).length} of ${answers.length}`;
    for (const model of models) await model.release();
    log(`${name}: ${row.score} right, on ${row.backend}, load ${row.load_s} s, cores busy ${row.cpu_load} for ${row.cpu_s} s, free ${row.free_mb} MB`);
    rows.push(row);
  };

  await dialog('agent', async () => [await loadChat(4096)], async (add, model) => {
    // While the user still types: the instructions and tools are read, and the first question only adds itself.
    const start = Date.now();
    const ready = await ask(model, [{ role: 'system', content: AGENT }, { role: 'user', content: 'Hi' }], TOOLS, EXACT, 1);
    add({ ask: '(prepare)', all_s: round((Date.now() - start) / 1000), read_n: [ready.read], prompt_n: ready.prompt });
    const messages = [{ role: 'system', content: AGENT }];
    for (const turn of AGENT_TURNS) {
      messages.push({ role: 'user', content: turn.ask });
      add({ ask: turn.ask, ...(await agentTurn(model, messages, turn, TOOLS)) });
    }
  });

  const tokens = (value) => Math.ceil(JSON.stringify(value).length / 4);
  /** Keeps the system message and what fits of the rest, starting at a question of the user. */
  const makeRoom = (window, cut) => {
    let firstKept = null;
    return (all) => {
      const [system, ...rest] = all;
      const size = (list) => list.reduce((sum, message) => sum + tokens(message.tool_calls || message.content) + 4, 0);
      const starts = rest.map((message, i) => (message.role === 'user' ? i : -1)).filter((i) => i >= 0);
      const last = starts[starts.length - 1];
      const from = (room) => { const i = starts.find((start) => size(rest.slice(start)) <= room); return i === undefined ? last : i; };
      const full = Math.floor((window - REPLY_ROOM) * 0.9) - size([system]);
      if (cut === 'a bit each turn') return [system, ...rest.slice(from(full))];
      const room = full - tokens(TOOLS);
      const kept = Math.max(0, rest.indexOf(firstKept));
      if (size(rest.slice(kept)) <= room) return [system, ...rest.slice(kept)];
      const start = from(room * 0.6);
      firstKept = rest[start];
      return [system, ...rest.slice(start)];
    };
  };
  for (const [name, { window, cut, system, tools, settings, photo }] of Object.entries(LONG_TALKS)) {
    if (photo && !vision) continue;
    const turns = photo ? [...TALK_TURNS.slice(0, PHOTO_AFTER), PHOTO_TURN, ...TALK_TURNS.slice(PHOTO_AFTER)] : TALK_TURNS;
    // Reads half as much with Qwen3.5. Other models do not change.
    const more = name !== 'before' ? { preserve_reasoning: true } : {};
    await dialog(`talk-${name}`, async () => [await loadChat(window, more)], async (add, model) => {
      const app = name !== 'before';
      const own = [...tools]; // grows when the model loads one
      if (app) {
        const start = Date.now();
        const ready = await ask(model, [{ role: 'system', content: system }, { role: 'user', content: 'Hi' }], own, settings, 1);
        add({ ask: '(prepare)', all_s: round((Date.now() - start) / 1000), read_n: [ready.read], prompt_n: ready.prompt });
      }
      const messages = [{ role: 'system', content: system }];
      const fit = makeRoom(window, cut);
      for (const turn of turns) {
        const asked = { role: 'user', content: turn.photo ? [{ type: 'image_url', image_url: { url: `file://${photos[turn.photo]}` } }, { type: 'text', text: turn.ask }] : turn.ask };
        messages.push(asked);
        const row = { ask: turn.ask };
        try {
          Object.assign(row, await agentTurn(model, messages, turn, own, settings, fit, REPLY_ROOM, app));
        } catch (error) {
          Object.assign(row, { read_n: [], calls: [], text: `FAILED: ${error.message}`, right: false });
          messages.push({ role: 'assistant', content: 'Sorry, something went wrong.', ...(app ? { reasoning_content: '' } : {}) });
        }
        if (turn.photo) asked.content = `[photo] ${turn.ask}`; // from the next question on, a line of text stands for it
        add(row);
      }
    });
  }

  // A small window, so that the chat gets full. The app then drops a good part at once, not a message a turn.
  await dialog('long-chat', async () => [await loadChat(1024)], async (add, model) => {
    const system = { role: 'system', content: 'You are a friendly travel guide. Answer in at most three sentences.' };
    let history = [];
    const size = (list) => list.reduce((sum, { content }) => sum + Math.ceil(content.length / 4) + 5, 0);
    for (const turn of CHAT_TURNS) {
      history.push({ role: 'user', content: turn.ask });
      const room = 1024 - 160 - 100;
      if (size(history) > room) while (size(history) > room * 0.6 && history.length > 1) history = history.slice(2);
      const reply = await ask(model, [system, ...history], null, CHAT);
      history.push({ role: 'assistant', content: reply.text });
      add({ ask: turn.ask, first_word_s: round(reply.first / 1000), all_s: round(reply.ms / 1000), read_n: [reply.read], prompt_n: reply.prompt, text: reply.text, right: turn.says.test(reply.text) });
    }
  });

  const translate = (model, words, from, to) => ask(model, [
    { role: 'system', content: `Translate from ${NAMES[from]} to ${NAMES[to]}. Reply with the translation only.` },
    { role: 'user', content: words },
  ], null, EXACT, 120);

  // Two people talk, each in their own language: what the other one said is written down and translated.
  if (speech) {
    await dialog('interpreter', async () => [
      await initLlama({ model: speech.model, mmproj: speech.mmproj, n_ctx: 1024, n_gpu_layers: layers, capabilities: ['audio-transcribe'] }),
      await loadChat(1024),
    ], async (add, voice, model) => {
      for (const clip of speech.clips.filter(({ language }) => language !== 'en')) {
        for (const language of [clip.language, undefined]) { // told, and left to the model to find out
          const start = Date.now();
          const heard = (await voice.transcribeAudio(clip.path, language ? { language } : {})).text;
          const speech_s = round((Date.now() - start) / 1000);
          const share = rightShare(heard, clip.text);
          const turn = { ask: `${clip.name}, ${clip.seconds} s, ${language || 'any language'}`, speech_s, heard_right: share, right: share > 0.85 };
          if (language) {
            const reply = await translate(model, heard, clip.language, 'en');
            Object.assign(turn, { first_word_s: round(speech_s + reply.first / 1000), all_s: round((Date.now() - start) / 1000), text: reply.text });
          }
          add(turn);
        }
      }
      const back = await translate(model, 'Yes, that sounds good. How much does it cost, and can I pay by card?', 'en', 'fr');
      add({ ask: 'the answer, into French', first_word_s: round(back.first / 1000), all_s: round(back.ms / 1000), text: back.text, right: /carte/i.test(back.text) });
    });
  }

  if (vision) {
    // Write down the text of a photo, then translate it. The photo is read once.
    await dialog('photo-text', async () => [await loadChat(4096)], async (add, model) => {
      for (const [name, lines] of Object.entries(PHOTOS)) {
        const messages = [{ role: 'user', content: [
          { type: 'image_url', image_url: { url: `file://${photos[name]}` } },
          { type: 'text', text: 'Write down the text in this photo exactly, line by line, in its language. Nothing else.' },
        ] }];
        const found = await ask(model, messages, null, EXACT);
        const share = rightShare(found.text, lines.join(''));
        add({ ask: `text of ${name}`, first_word_s: round(found.first / 1000), all_s: round(found.ms / 1000), read_n: [found.read], prompt_n: found.prompt, read_right: share, text: found.text, right: share > 0.85 });
        messages.push({ role: 'assistant', content: found.text }, { role: 'user', content: 'Translate that text to English, line by line. Nothing else.' });
        const english = await ask(model, messages, null, EXACT);
        add({ ask: `${name} in English`, first_word_s: round(english.first / 1000), all_s: round(english.ms / 1000), read_n: [english.read], prompt_n: english.prompt, text: english.text, right: (name.startsWith('sign') ? /Tuesday[^]*Saturday[^]*closed/i : /fish/i).test(english.text) });
      }
    });

    // An agent that gets a photo in the middle of a chat, and has to use what is on it.
    await dialog('agent-photo', async () => [await loadChat(4096)], async (add, model) => {
      const messages = [{ role: 'system', content: AGENT }, { role: 'user', content: 'Where is my order 4512?' }];
      add({ ask: messages[1].content, ...(await agentTurn(model, messages, AGENT_TURNS[0], TOOLS)) });
      const question = 'Create a task to call this bakery tomorrow at 9, with its phone number in the title.';
      const at = messages.push({ role: 'user', content: [{ type: 'image_url', image_url: { url: `file://${photos.sign_fr_640}` } }, { type: 'text', text: question }] }) - 1;
      add({ ask: question, ...(await agentTurn(model, messages, { call: 'create_task', args: /55 ?01 ?42 ?88/, says: /./ }, TOOLS)) });
      // From the next turn on, a line of text stands for the photo.
      messages[at] = { role: 'user', content: `[photo] ${question}` };
      const next = { ask: 'And will it rain there in Lyon?', call: 'weather__get_forecast', args: /Lyon/i, says: /rain|yes|pleu|pluv|pluie/i };
      messages.push({ role: 'user', content: next.ask });
      add({ ask: next.ask, ...(await agentTurn(model, messages, next, TOOLS)) });
    });
  }
  return rows;
};
