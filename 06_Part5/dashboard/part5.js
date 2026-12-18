(() => {
  const data = window.PART5;
  const el = (id) => document.getElementById(id);
  const number = (n) => Number(n).toLocaleString("en-US");
  const decimal = (n, places = 2) => Number(n).toFixed(places);
  const text = (id, value) => { el(id).textContent = value; };
  const node = (name, value) => {
    const item = document.createElement(name);
    item.textContent = value;
    return item;
  };

  function cards(container, items) {
    container.replaceChildren(...items.map(([label, value]) => {
      const card = node("div", "");
      card.className = "kpi";
      card.append(node("strong", value), document.createTextNode(label));
      return card;
    }));
  }

  function table(container, title, headings, records) {
    const output = document.createElement("table");
    output.append(node("caption", title));
    const heading = output.createTHead().insertRow();
    for (const label of headings) {
      const cell = node("th", label);
      cell.scope = "col";
      heading.append(cell);
    }
    const body = output.createTBody();
    for (const values of records) {
      const row = body.insertRow();
      for (const value of values) row.append(node("td", value));
    }
    container.replaceChildren(output);
  }

  const lstm = data.lstm.matched_test_metrics.find((row) => row.Model === "LSTM");
  const weather = data.lstm.matched_test_metrics.find((row) => row.Model === "Weather-enhanced LR");
  const benchmark = data.gpu.results[data.gpu.results.length - 1];
  const stream = data.streaming.summary;
  const airflow = data.airflow.run;
  cards(el("p5-kpis"), [
    ["LSTM test MAE", decimal(lstm.MAE, 3)],
    ["CUDA counting speedup at 5M rows", decimal(benchmark.speedup_including_transfers) + "×"],
    ["Strict pickups replayed in Spark", number(stream.accepted_rows)],
    ["Airflow scheduler run", airflow.state],
  ]);
  text("p5-forecast-copy", "All rows below use the same " + number(lstm.Observations) +
    " test zone-hours. Validation selected epoch " + data.lstm.best_epoch + ". " +
    "LSTM and Weather-enhanced LR had MAEs of " + decimal(lstm.MAE, 3) + " and " + decimal(weather.MAE, 3) + " pickups.");
  table(el("p5-model-table"), "Matched held-out scores", ["Model", "MAE", "RMSE", "R²", "WAPE"],
    data.lstm.matched_test_metrics.map((row) => [
      row.Model, decimal(row.MAE, 4), decimal(row.RMSE, 4), decimal(row.R2, 4), decimal(row.WAPE_Pct) + "%",
    ]));
  const timings = data.lstm.benchmark_median_seconds;
  text("p5-lstm-timing", "The same 65,536 training windows took " + decimal(timings.cpu, 3) +
    " s on CPU and " + decimal(timings.cuda, 3) + " s on GPU per epoch, using the median of three trials.");
  text("p5-gpu-copy", "The GPU time includes host-to-device and device-to-host copies. At 5M rows, counting was " +
    decimal(benchmark.speedup_including_transfers) + "× faster. Including shared CPU cleaning and key preparation, speedup was " +
    decimal(benchmark.speedup_with_shared_preparation, 3) + "×. Every output bin matched.");
  table(el("p5-gpu-table"), "Median aggregation time", ["Raw rows", "CPU ms", "GPU ms", "GPU kernel ms", "CPU / GPU"],
    data.gpu.results.map((row) => [
      number(row.raw_rows), decimal(row.cpu_ms), decimal(row.gpu_ms), decimal(row.kernel_ms), decimal(row.speedup_including_transfers) + "×",
    ]));

  text("p5-replay-copy", stream.date_nyc + " NYC · " + stream.batches +
    " chronological micro-batches. Both hourly and two-hour rolling totals matched the batch calculation.");
  const slider = el("p5-batch");
  let replaySource = data.streaming;
  let playTimer;
  let liveTimer;
  function draw() {
    slider.max = replaySource.snapshots.length;
    const index = Number(slider.value) - 1;
    const row = replaySource.snapshots[index];
    const perf = replaySource.performance[index];
    text("p5-batch-index", row.batch + " / " + replaySource.snapshots.length);
    text("p5-stream-status", row.window_start_nyc + " to " + row.window_end_nyc + " NYC");
    cards(el("p5-stream-kpis"), [
      ["Window pickups", number(row.window_pickups)],
      ["Busiest zone", data.zones[row.top_zone_id] || String(row.top_zone_id)],
      ["Pickups in busiest zone", number(row.top_zone_pickups)],
      ["Spark rows/s for this batch", number(Math.round(perf.spark_processed_rows_per_second))],
    ]);

    const bars = replaySource.rankings.filter((item) => item.batch === row.batch);
    const svg = d3.select("#p5-ranking");
    svg.selectAll("*").remove();
    const x = d3.scaleLinear().domain([0, d3.max(bars, (item) => item.pickups)]).nice().range([225, 820]);
    const y = d3.scaleBand().domain(bars.map((item) => item.zone_id)).range([15, 250]).padding(.26);
    svg.append("g").attr("transform", "translate(225,0)").call(
      d3.axisLeft(y).tickFormat((id) => data.zones[id] || String(id)));
    svg.append("g").attr("transform", "translate(0,251)").call(d3.axisBottom(x).ticks(5));
    svg.append("g").selectAll("rect").data(bars).join("rect")
      .attr("x", x(0)).attr("width", (item) => x(item.pickups) - x(0)).attr("height", y.bandwidth())
      .attr("y", (item) => y(item.zone_id)).attr("fill", (item) => item.rank === 1 ? "#b65123" : "#27718e")
      .append("title").text((item) => number(item.pickups) + " pickups");
  }

  function pause() {
    clearInterval(playTimer);
    playTimer = undefined;
    text("p5-play", "Play replay");
  }

  slider.addEventListener("input", () => { pause(); draw(); });
  el("p5-play").addEventListener("click", () => {
    if (playTimer) { pause(); return; }
    clearInterval(liveTimer);
    liveTimer = undefined;
    text("p5-live", "Follow local Spark");
    replaySource = data.streaming;
    slider.max = replaySource.snapshots.length;
    if (+slider.value >= +slider.max) slider.value = 1;
    draw();
    text("p5-play", "Pause replay");
    playTimer = setInterval(() => {
      if (+slider.value >= +slider.max) { pause(); return; }
      slider.value = Number(slider.value) + 1;
      draw();
    }, 1150);
  });

  el("p5-live").addEventListener("click", async () => {
    if (liveTimer) {
      clearInterval(liveTimer);
      liveTimer = undefined;
      text("p5-live", "Follow local Spark");
      replaySource = data.streaming;
      draw();
      return;
    }
    if (location.protocol === "file:") {
      text("p5-stream-status", "Open the dashboard through the local server for live Spark updates.");
      return;
    }
    pause();
    async function update() {
      try {
        const response = await fetch("/api/replay", { cache: "no-store" });
        if (!response.ok) throw new Error("No live replay file");
        replaySource = await response.json();
        slider.max = replaySource.snapshots.length;
        slider.value = replaySource.snapshots.length;
        draw();
      } catch {
        text("p5-stream-status", "Waiting for the local Spark replay to write its first batch.");
      }
    }
    text("p5-live", "Stop following");
    await update();
    liveTimer = setInterval(update, 1500);
  });
  draw();

  text("p5-airflow-copy", "Airflow ran all " + data.airflow.tasks.length + " tasks. The one-day run published " +
    number(data.airflowSummary.total_strict_pickups) + " strict pickups to the dashboard feed and SQLite. " +
    "The Ridge model from this run is a pipeline check with its own time split.");
  table(el("p5-airflow-table"), "Scheduler task results", ["Task", "State", "Seconds"],
    data.airflow.tasks.map((task) => [task.task_id.replaceAll("_", " "), task.state, decimal(task.duration)]));

  const hourly = data.airflowHourly;
  const hourlySvg = d3.select("#p5-airflow-hourly");
  const hourX = d3.scaleLinear().domain([0, hourly.length - 1]).range([60, 850]);
  const hourlyY = d3.scaleLinear().domain([0, d3.max(hourly, (row) => row.pickups)]).nice().range([225, 24]);
  hourlySvg.append("g").attr("transform", "translate(0,225)").call(
    d3.axisBottom(hourX).tickValues([0, 4, 8, 12, 16, 20, 23]).tickFormat((hour) => String(hour).padStart(2, "0") + ":00"));
  hourlySvg.append("g").attr("transform", "translate(60,0)").call(d3.axisLeft(hourlyY).ticks(4));
  hourlySvg.append("path").datum(hourly).attr("fill", "none").attr("stroke", "#246b86").attr("stroke-width", 2.4)
    .attr("d", d3.line().x((row, index) => hourX(index)).y((row) => hourlyY(row.pickups)));
  hourlySvg.append("text").attr("x", 60).attr("y", 15).attr("font-size", 13).text("NYC pickups per hour · " + data.airflowSummary.demo_day_nyc);

  const select = el("p5-question");
  data.assistantExamples.forEach((entry, index) => {
    const option = node("option", entry.question);
    option.value = index;
    select.append(option);
  });
  function show(answer) {
    const out = el("p5-answer");
    out.replaceChildren();
    if (answer.status === "abstain") {
      out.append(node("p", answer.reason));
      return;
    }
    if (answer.rows?.length) {
      const fields = Object.keys(answer.rows[0]);
      table(out, "SQL result", fields, answer.rows.map((row) => fields.map((key) => String(row[key]))));
      out.append(node("p", "Source: " + answer.citations.join(", ")));
      return;
    }
    if (answer.answer) out.append(node("p", answer.answer));
    for (const passage of answer.passages || []) {
      const item = node("article", "");
      item.append(node("strong", passage.source + " [" + passage.citation + "]"), node("p", passage.text));
      out.append(item);
    }
  }
  el("p5-assistant-form").addEventListener("submit", (event) => {
    event.preventDefault();
    show(data.assistantExamples[+select.value].response);
  });
  el("p5-custom-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const out = el("p5-answer");
    if (location.protocol === "file:") {
      out.replaceChildren(node("p", "Run the local server to submit new questions."));
      return;
    }
    out.replaceChildren(node("p", "Looking up the answer…"));
    try {
      const response = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: el("p5-custom").value }),
      });
      if (!response.ok) throw new Error("Assistant request failed");
      show(await response.json());
    } catch {
      out.replaceChildren(node("p", "The local assistant could not answer. Try a saved question."));
    }
  });
  if (data.assistantExamples.length) show(data.assistantExamples[0].response);
  text("p5-assistant-notes", "Part 4 evaluation on 48 project questions: rule-based SQL accuracy " +
    decimal(data.part4.baseline.sql_accuracy * 100, 0) + "%, Qwen + tools SQL accuracy " +
    decimal(data.part4.llm.sql_accuracy * 100, 2) + "%. The demo defaults to the rule-based and evidence paths.");
  const qwen = data.qwenExample;
  text("p5-qwen-example", "“" + qwen.question + "” returned " + number(Object.values(qwen.answer)[0]) +
    " pickups, the full-year total. The January result was " + number(qwen.expected) + ".");
})();

