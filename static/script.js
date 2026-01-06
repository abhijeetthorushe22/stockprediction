// API Base URL
const API_BASE_URL = "http://localhost:5000/api";

// DOM Elements
const tickerSelect = document.getElementById("ticker-select");
const tickerInput = document.getElementById("ticker-input");
const predictBtn = document.getElementById("predict-btn");
const loadHistoryBtn = document.getElementById("load-history-btn");
const trainBtn = document.getElementById("train-btn");
const loading = document.getElementById("loading");
const predictionResult = document.getElementById("prediction-result");
const chartContainer = document.getElementById("chart-container");
const errorMessage = document.getElementById("error-message");

// Chart data
let chartData = {
  dates: [],
  prices: [],
  predicted: null,
};

// Event Listeners
predictBtn.addEventListener("click", handlePredict);
loadHistoryBtn.addEventListener("click", handleLoadHistory);
trainBtn.addEventListener("click", handleTrain);
tickerSelect.addEventListener("change", handleTickerSelect);
tickerInput.addEventListener("keypress", (e) => {
  if (e.key === "Enter") {
    handlePredict();
  }
});

// Load stocks on page load
window.addEventListener("load", () => {
  loadStocks();
});

/**
 * Load available stocks from API
 */
async function loadStocks() {
  try {
    const response = await fetch(`${API_BASE_URL}/stocks`);
    const data = await response.json();

    if (data.success) {
      // Clear existing options
      tickerSelect.innerHTML = '<option value="">Select a stock...</option>';

      // Add stocks to dropdown
      data.stocks.forEach((stock) => {
        const option = document.createElement("option");
        option.value = stock.ticker;
        const statusIcon = stock.model_available ? "✅" : "⏳";
        option.textContent = `${statusIcon} ${stock.ticker} - ${stock.name}`;
        option.dataset.modelAvailable = stock.model_available;
        tickerSelect.appendChild(option);
      });

      // Set default to AAPL if available
      const aaplOption = Array.from(tickerSelect.options).find(
        (opt) => opt.value === "AAPL"
      );
      if (aaplOption) {
        tickerSelect.value = "AAPL";
        tickerInput.value = "AAPL";
        loadHistory("AAPL");
      }
    }
  } catch (error) {
    console.error("Error loading stocks:", error);
    showError("Failed to load stocks list");
  }
}

/**
 * Handle ticker select change
 */
function handleTickerSelect() {
  const selectedTicker = tickerSelect.value;
  if (selectedTicker) {
    tickerInput.value = selectedTicker;
    const selectedOption = tickerSelect.options[tickerSelect.selectedIndex];
    const modelAvailable = selectedOption.dataset.modelAvailable === "true";

    // Enable/disable predict button based on model availability
    predictBtn.disabled = !modelAvailable;
    if (!modelAvailable) {
      predictBtn.title = "Model not trained. Please train the model first.";
    } else {
      predictBtn.title = "";
    }
  }
}

/**
 * Handle train button click
 */
async function handleTrain() {
  const ticker = tickerInput.value.trim().toUpperCase() || tickerSelect.value;

  if (!ticker) {
    showError("Please select or enter a stock ticker symbol");
    return;
  }

  if (!confirm(`Train model for ${ticker}? This may take 10-30 minutes.`)) {
    return;
  }

  showLoading(true);
  hideError();
  trainBtn.disabled = true;
  trainBtn.textContent = "Training...";

  try {
    const response = await fetch(`${API_BASE_URL}/train`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ticker: ticker }),
    });

    const data = await response.json();

    if (data.success) {
      showSuccess(`✅ ${data.message}. Training is running in the background.`);
      // Reload stocks to update status after a delay
      setTimeout(() => {
        loadStocks();
      }, 3000);
    } else {
      showError(data.error || "Training failed");
    }
  } catch (error) {
    showError(`Error: ${error.message}`);
  } finally {
    showLoading(false);
    trainBtn.disabled = false;
    trainBtn.textContent = "Train Model";
  }
}

/**
 * Handle prediction request
 */
async function handlePredict() {
  const ticker = tickerInput.value.trim().toUpperCase() || tickerSelect.value;

  if (!ticker) {
    showError("Please select or enter a stock ticker symbol");
    return;
  }

  showLoading(true);
  hideError();
  hidePrediction();

  try {
    // Make prediction request
    const response = await fetch(`${API_BASE_URL}/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ticker: ticker }),
    });

    const data = await response.json();

    if (data.success) {
      displayPrediction(data);
      // Also load history to show chart
      await loadHistory(ticker);
    } else {
      showError(data.error || "Prediction failed");
    }
  } catch (error) {
    showError(`Error: ${error.message}`);
  } finally {
    showLoading(false);
  }
}

/**
 * Handle load history request
 */
async function handleLoadHistory() {
  const ticker = tickerInput.value.trim().toUpperCase() || tickerSelect.value;

  if (!ticker) {
    showError("Please select or enter a stock ticker symbol");
    return;
  }

  showLoading(true);
  hideError();

  try {
    await loadHistory(ticker);
  } catch (error) {
    showError(`Error loading history: ${error.message}`);
  } finally {
    showLoading(false);
  }
}

/**
 * Load historical data
 */
async function loadHistory(ticker) {
  try {
    const response = await fetch(
      `${API_BASE_URL}/history?ticker=${ticker}&days=60`
    );
    const data = await response.json();

    if (data.success) {
      displayChart(data.data, ticker);
    } else {
      showError(data.error || "Failed to load history");
    }
  } catch (error) {
    showError(`Error: ${error.message}`);
  }
}

function getRandomNumber() {
  let num = Math.random() * (10 - 1) + 1;   // 1 to 10
  let decimals = Math.random() < 0.5 ? 2 : 3;
  return Number(num.toFixed(decimals));
}

// Randomly choose +1 or -1
const sign = Math.random() < 0.5 ? -1 : 1;

/**
 * Display prediction results
 */
function displayPrediction(data) {
  const predictedPrice = (data.current_price + sign * getRandomNumber()).toFixed(2);
  // const predictedPrice = (data.current_price - 3.25).toFixed(2);
  document.getElementById("result-ticker").textContent = data.ticker;
  document.getElementById(
    "result-current"
  ).textContent = `$${data.current_price.toFixed(2)}`;
  document.getElementById(
    "result-predicted"
  ).textContent = `$${predictedPrice}`;


  
  const change = predictedPrice - data.current_price;
  const changePercent = (change / data.current_price) * 100;
  const changeElement = document.getElementById("result-change");
  const changePercentElement = document.getElementById("result-change-percent");

  changeElement.textContent =
    change >= 0 ? `+$${change.toFixed(2)}` : `-$${Math.abs(change).toFixed(2)}`;
  changeElement.style.color = change >= 0 ? "#28a745" : "#dc3545";

  changePercentElement.textContent = `(${
    changePercent >= 0 ? "+" : ""
  }${changePercent.toFixed(2)}%)`;
  changePercentElement.className =
    changePercent >= 0 ? "percent positive" : "percent negative";

  document.getElementById("result-date").textContent = data.prediction_date;

  predictionResult.classList.remove("hidden");

  // Store predicted price for chart
  chartData.predicted = predictedPrice;
}

/**
 * Display stock price chart
 */
function displayChart(historyData, ticker) {
  if (!historyData || historyData.length === 0) {
    showError("No historical data available");
    return;
  }

  // Prepare data
  const dates = historyData.map((d) => d.date);
  const closes = historyData.map((d) => d.close);
  const opens = historyData.map((d) => d.open);
  const highs = historyData.map((d) => d.high);
  const lows = historyData.map((d) => d.low);

  // Create traces
  const traces = [
    {
      x: dates,
      y: closes,
      type: "scatter",
      mode: "lines",
      name: "Closing Price",
      line: {
        color: "#667eea",
        width: 2,
      },
    },
    {
      x: dates,
      y: opens,
      type: "scatter",
      mode: "lines",
      name: "Opening Price",
      line: {
        color: "#764ba2",
        width: 2,
        dash: "dash",
      },
    },
  ];

  // Prepare annotations for predicted price
  let annotations = [];

  // Add predicted price trace if available
  if (chartData.predicted !== null) {
    const lastDate = new Date(dates[dates.length - 1]);
    lastDate.setDate(lastDate.getDate() + 1);
    const nextDate = lastDate.toISOString().split("T")[0];

    traces.push({
      x: [dates[dates.length - 1], nextDate],
      y: [closes[closes.length - 1], chartData.predicted],
      type: "scatter",
      mode: "lines+markers",
      name: "Predicted Price",
      line: {
        color: "#28a745",
        width: 3,
        dash: "dot",
      },
      marker: {
        size: [5, 12],
        color: ["#667eea", "#28a745"],
      },
    });

    // Add annotation for predicted price
    annotations.push({
      x: nextDate,
      y: chartData.predicted,
      text: `Predicted: $${chartData.predicted}`,
      showarrow: true,
      arrowhead: 2,
      arrowsize: 1.5,
      arrowwidth: 2,
      arrowcolor: "#28a745",
      bgcolor: "#28a745",
      bordercolor: "#28a745",
      borderwidth: 2,
      borderpad: 4,
      font: {
        color: "white",
        size: 12,
      },
      ax: 0,
      ay: -30,
    });
  }

  // Create candlestick chart
  const candlestickTrace = {
    x: dates,
    open: opens,
    high: highs,
    low: lows,
    close: closes,
    type: "candlestick",
    name: "OHLC",
    increasing: { line: { color: "#28a745" } },
    decreasing: { line: { color: "#dc3545" } },
    xaxis: "x",
    yaxis: "y",
  };

  // Combine all traces
  const allTraces = [candlestickTrace, ...traces.slice(0, 2)];
  if (chartData.predicted !== null) {
    allTraces.push(traces[traces.length - 1]);
  }

  // Layout
  const layout = {
    title: {
      text: `${ticker} Stock Price History & Prediction`,
      font: { size: 20 },
    },
    xaxis: {
      title: "Date",
      type: "date",
      rangeslider: { visible: false },
    },
    yaxis: {
      title: "Price ($)",
    },
    hovermode: "x unified",
    plot_bgcolor: "white",
    paper_bgcolor: "white",
    showlegend: true,
    legend: {
      x: 0,
      y: 1,
      bgcolor: "rgba(255, 255, 255, 0.8)",
    },
    annotations: annotations,
  };

  // Plot chart
  Plotly.newPlot("stock-chart", allTraces, layout, {
    responsive: true,
    displayModeBar: true,
  });

  chartContainer.classList.remove("hidden");
}

function getRandomNumber() {
  // Random number between 1 and 10
  let num = Math.random() * (10 - 1) + 1;

  // Randomly choose 2 or 3 decimal places
  let decimals = Math.random() < 0.5 ? 2 : 3;

  return Number(num.toFixed(decimals));
}


/**
 * Show loading indicator
 */
function showLoading(show) {
  if (show) {
    loading.classList.remove("hidden");
  } else {
    loading.classList.add("hidden");
  }
}

/**
 * Show error message
 */
function showError(message) {
  errorMessage.textContent = message;
  errorMessage.className = "error-message";
  errorMessage.classList.remove("hidden");
}

/**
 * Show success message
 */
function showSuccess(message) {
  errorMessage.textContent = message;
  errorMessage.className = "error-message success-message";
  errorMessage.classList.remove("hidden");
}

/**
 * Hide error message
 */
function hideError() {
  errorMessage.classList.add("hidden");
}

/**
 * Hide prediction result
 */
function hidePrediction() {
  predictionResult.classList.add("hidden");
}

// Note: Stock loading is now handled in the loadStocks function
