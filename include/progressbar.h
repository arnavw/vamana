#ifndef __PROGRESSBAR_HPP
#define __PROGRESSBAR_HPP

#include <chrono>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

class progressbar {
 public:
  // default destructor
  ~progressbar() = default;

  // delete everything else
  progressbar(progressbar const&) = delete;
  progressbar& operator=(progressbar const&) = delete;
  progressbar(progressbar&&) = delete;
  progressbar& operator=(progressbar&&) = delete;

  // default constructor, must call set_niter later
  inline progressbar();
  inline progressbar(int n, bool showbar = true, std::ostream& out = std::cerr);

  // reset bar to use it again
  inline void reset();
  // set number of loop iterations
  inline void set_niter(int iter);

  // choose your style
  inline void set_done_char(const std::string& sym) { done_char = sym; }
  inline void set_todo_char(const std::string& sym) { todo_char = sym; }
  inline void set_opening_bracket_char(const std::string& sym) {
    opening_bracket_char = sym;
  }
  inline void set_closing_bracket_char(const std::string& sym) {
    closing_bracket_char = sym;
  }

  // to show only the percentage
  inline void show_bar(bool flag = true) { do_show_bar = flag; }

  // set the output stream
  inline void set_output_stream(const std::ostream& stream) {
    output.rdbuf(stream.rdbuf());
  }

  // increment the progress bar by 1
  inline void update();

  // increment the progress bar by 'inc'
  inline void update(int inc);

 private:
  int progress;
  int n_cycles;
  int last_perc;
  bool do_show_bar;
  bool update_is_called;

  std::string done_char;
  std::string todo_char;
  std::string opening_bracket_char;
  std::string closing_bracket_char;

  std::ostream& output;
  std::chrono::steady_clock::time_point start_time;
};

inline progressbar::progressbar()
    : progress(0),
      n_cycles(0),
      last_perc(0),
      do_show_bar(true),
      update_is_called(false),
      done_char("#"),
      todo_char(" "),
      opening_bracket_char("["),
      closing_bracket_char("]"),
      output(std::cerr),
      start_time(std::chrono::steady_clock::now()) {
}

inline progressbar::progressbar(int n, bool showbar, std::ostream& out)
    : progress(0),
      n_cycles(n),
      last_perc(0),
      do_show_bar(showbar),
      update_is_called(false),
      done_char("#"),
      todo_char(" "),
      opening_bracket_char("["),
      closing_bracket_char("]"),
      output(out),
      start_time(std::chrono::steady_clock::now()) {
}

inline void progressbar::reset() {
  progress = 0;
  update_is_called = false;
  last_perc = 0;
  start_time = std::chrono::steady_clock::now();
}

inline void progressbar::set_niter(int niter) {
  if (niter <= 0)
    throw std::invalid_argument(
        "progressbar::set_niter: number of iterations null or negative");
  n_cycles = niter;
  return;
}

// Update by 1 (for backward compatibility)
inline void progressbar::update() {
  update(1);
}

// Update by 'inc' steps in a single call
inline void progressbar::update(int inc) {
  if (n_cycles == 0)
    throw std::runtime_error("progressbar::update: number of cycles not set");
  if (inc <= 0) return;

  // If first time, print initial bar or initial percentage
  if (!update_is_called) {
    if (do_show_bar) {
      output << opening_bracket_char;
      for (int _ = 0; _ < 50; _++) output << todo_char;
      output << closing_bracket_char << " 0%| 0/" << n_cycles
             << " [00:00<??:??, --it/s]";
    } else {
      output << "0%";
    }
    update_is_called = true;
  }

  // Increase progress by inc, but clamp if it goes beyond last iteration
  progress += inc;
  if (progress > n_cycles - 1) {
    progress = n_cycles - 1;
  }

  // compute percentage
  int perc = static_cast<int>(100.0 * progress / (n_cycles - 1));
  if (perc < last_perc) return;

  // Calculate elapsed time
  auto now = std::chrono::steady_clock::now();
  auto elapsed_seconds =
      std::chrono::duration_cast<std::chrono::seconds>(now - start_time)
          .count();

  // Calculate rate (iterations per second)
  double rate = (elapsed_seconds > 0)
                    ? static_cast<double>(progress) / elapsed_seconds
                    : 0.0;

  // Calculate ETA
  double eta = (rate > 0) ? (n_cycles - progress) / rate : 0;

  // Helper to format time
  auto format_time = [](long seconds) -> std::string {
    std::stringstream ss;
    if (seconds >= 86400) {
      // Format as DDd HH:MM:SS
      int days = seconds / 86400;
      int hours = (seconds % 86400) / 3600;
      int mins = (seconds % 3600) / 60;
      int secs = seconds % 60;
      ss << days << "d " << std::setfill('0') << std::setw(2) << hours << ":"
         << std::setfill('0') << std::setw(2) << mins << ":"
         << std::setfill('0') << std::setw(2) << secs;
    } else if (seconds >= 3600) {
      // Format as HH:MM:SS
      int hours = seconds / 3600;
      int mins = (seconds % 3600) / 60;
      int secs = seconds % 60;
      ss << std::setfill('0') << std::setw(2) << hours << ":"
         << std::setfill('0') << std::setw(2) << mins << ":"
         << std::setfill('0') << std::setw(2) << secs;
    } else {
      // Format as MM:SS
      int mins = seconds / 60;
      int secs = seconds % 60;
      ss << std::setfill('0') << std::setw(2) << mins << ":"
         << std::setfill('0') << std::setw(2) << secs;
    }
    return ss.str();
  };

  std::stringstream time_str;
  time_str << format_time(elapsed_seconds) << "<" << format_time((long)eta);

  // Convert rate to string
  std::stringstream rate_str;
  if (rate < 0.1) {
    rate_str << std::fixed << std::setprecision(2) << rate;
  } else {
    rate_str << std::fixed << std::setprecision(1) << rate;
  }

  if (do_show_bar) {
    // Clear the line
    output << "\r";

    // Draw the full bar
    output << opening_bracket_char;
    int filled = (perc * 50) / 100;
    for (int i = 0; i < 50; ++i) {
      if (i < filled)
        output << done_char;
      else
        output << todo_char;
    }

    // Add percentage, progress fraction, time, and rate
    output << closing_bracket_char << " " << std::setw(3) << perc << "%|"
           << " " << progress << "/" << n_cycles << " [" << time_str.str()
           << ", " << rate_str.str() << "it/s]";
  } else {
    output << "\r" << perc << "%";
  }

  last_perc = perc;
  // Flush
  output << std::flush;
}

#endif