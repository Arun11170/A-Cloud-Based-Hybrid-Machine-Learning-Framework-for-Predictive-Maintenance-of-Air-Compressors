import axios from "axios";

// Provide a base URL, fallback to localhost:8000 for development if not provided in env.
export const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export const apiClient = axios.create({
  baseURL: `${API_BASE_URL}/api/v1`,
  headers: {
    "Content-Type": "application/json",
  },
  timeout: 10000,
});

// Centralized API Error Handling Interceptor
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    // We can expand this to trigger global toasts or logging
    const message = error.response?.data?.detail || error.message || "An unknown network error occurred";
    console.error("[API Error]", message);
    return Promise.reject(new Error(message));
  }
);
