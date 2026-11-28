#include <opencv2/core.hpp>
#include <opencv2/face.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kFaceSize = 160;
constexpr double kDefaultThreshold = 65.0; // LBPH: lower is a closer match.

struct Entry {
  int label{};
  std::string name;
  fs::path image;
};

struct Paths {
  fs::path root{"data"};
  fs::path registry{root / "people.tsv"};
  fs::path photos{root / "photos"};
  fs::path model{root / "model.yml"};
};

void ensureStorage(const Paths& paths) {
  fs::create_directories(paths.photos);
  if (!fs::exists(paths.registry)) std::ofstream(paths.registry).close();
}

bool validName(const std::string& name) {
  return !name.empty() && name.size() <= 80 &&
         name.find_first_of("\t\r\n") == std::string::npos;
}

std::vector<Entry> readRegistry(const Paths& paths) {
  std::vector<Entry> entries;
  std::ifstream file(paths.registry);
  std::string line;
  while (std::getline(file, line)) {
    std::stringstream row(line);
    std::string labelText, name, imageText;
    if (std::getline(row, labelText, '\t') && std::getline(row, name, '\t') &&
        std::getline(row, imageText)) {
      try {
        entries.push_back({std::stoi(labelText), name, imageText});
      } catch (const std::exception&) {
        std::cerr << "Skipping malformed registry record.\n";
      }
    }
  }
  return entries;
}

void writeRegistry(const Paths& paths, const std::vector<Entry>& entries) {
  std::ofstream file(paths.registry, std::ios::trunc);
  if (!file) throw std::runtime_error("Cannot write " + paths.registry.string());
  for (const auto& entry : entries) {
    file << entry.label << '\t' << entry.name << '\t' << entry.image.generic_string() << '\n';
  }
}

std::optional<int> existingLabel(const std::vector<Entry>& entries, const std::string& name) {
  for (const auto& entry : entries) if (entry.name == name) return entry.label;
  return std::nullopt;
}

int nextLabel(const std::vector<Entry>& entries) {
  int largest = 0;
  for (const auto& entry : entries) largest = std::max(largest, entry.label);
  return largest + 1;
}

cv::Mat normaliseFace(const cv::Mat& image, const cv::Rect& box) {
  cv::Mat gray;
  if (image.channels() == 1) gray = image;
  else cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  cv::Mat face = gray(box).clone();
  cv::resize(face, face, cv::Size(kFaceSize, kFaceSize), 0, 0, cv::INTER_CUBIC);
  cv::equalizeHist(face, face);
  return face;
}

std::optional<cv::Rect> largestFace(cv::CascadeClassifier& detector, const cv::Mat& image) {
  cv::Mat gray;
  if (image.channels() == 1) gray = image;
  else cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  cv::equalizeHist(gray, gray);
  std::vector<cv::Rect> faces;
  detector.detectMultiScale(gray, faces, 1.1, 5, 0, cv::Size(60, 60));
  if (faces.empty()) return std::nullopt;
  return *std::max_element(faces.begin(), faces.end(), [](const cv::Rect& a, const cv::Rect& b) {
    return a.area() < b.area();
  });
}

bool trainModel(const Paths& paths, bool quiet = false) {
  const auto entries = readRegistry(paths);
  std::vector<cv::Mat> samples;
  std::vector<int> labels;
  for (const auto& entry : entries) {
    cv::Mat face = cv::imread(entry.image.string(), cv::IMREAD_GRAYSCALE);
    if (face.empty()) {
      std::cerr << "Warning: cannot read enrolled image " << entry.image << "\n";
      continue;
    }
    samples.push_back(face);
    labels.push_back(entry.label);
  }
  if (samples.empty()) {
    std::error_code error;
    fs::remove(paths.model, error);
    if (!quiet) std::cout << "No enrolled faces. Model cleared.\n";
    return false;
  }
  auto recognizer = cv::face::LBPHFaceRecognizer::create(1, 8, 8, 8, kDefaultThreshold);
  recognizer->train(samples, labels);
  recognizer->save(paths.model.string());
  if (!quiet) std::cout << "Trained local model with " << samples.size() << " photos.\n";
  return true;
}

std::map<int, std::string> labelNames(const std::vector<Entry>& entries) {
  std::map<int, std::string> result;
  for (const auto& entry : entries) result[entry.label] = entry.name;
  return result;
}

void addPerson(const Paths& paths, cv::CascadeClassifier& detector, const std::string& name,
               const std::vector<std::string>& sources) {
  if (!validName(name)) throw std::runtime_error("Name must be 1-80 characters and cannot contain tabs or newlines.");
  if (sources.empty()) throw std::runtime_error("Provide at least one image.");
  auto entries = readRegistry(paths);
  const int label = existingLabel(entries, name).value_or(nextLabel(entries));
  int added = 0;
  for (const auto& source : sources) {
    const cv::Mat image = cv::imread(source);
    if (image.empty()) {
      std::cerr << "Skipping unreadable image: " << source << "\n";
      continue;
    }
    const auto face = largestFace(detector, image);
    if (!face) {
      std::cerr << "Skipping (no face found): " << source << "\n";
      continue;
    }
    const cv::Mat prepared = normaliseFace(image, *face);
    const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const fs::path destination = paths.photos / (std::to_string(label) + "_" + std::to_string(stamp) + "_" + std::to_string(added) + ".png");
    if (!cv::imwrite(destination.string(), prepared)) throw std::runtime_error("Could not save " + destination.string());
    entries.push_back({label, name, destination});
    ++added;
  }
  if (added == 0) throw std::runtime_error("No usable faces were found; registry was unchanged.");
  writeRegistry(paths, entries);
  trainModel(paths);
  std::cout << "Added " << added << " photo(s) for " << name << ".\n";
}

void removePerson(const Paths& paths, const std::string& name) {
  const auto entries = readRegistry(paths);
  std::vector<Entry> kept;
  int removed = 0;
  for (const auto& entry : entries) {
    if (entry.name == name) {
      std::error_code error;
      fs::remove(entry.image, error);
      ++removed;
    } else kept.push_back(entry);
  }
  if (removed == 0) throw std::runtime_error("No enrolled person named '" + name + "'.");
  writeRegistry(paths, kept);
  trainModel(paths);
  std::cout << "Removed " << name << " and " << removed << " photo(s).\n";
}

void listPeople(const Paths& paths) {
  const auto entries = readRegistry(paths);
  std::map<std::string, int> counts;
  for (const auto& entry : entries) ++counts[entry.name];
  if (counts.empty()) { std::cout << "No people enrolled.\n"; return; }
  for (const auto& [name, count] : counts) std::cout << name << " (" << count << " photo" << (count == 1 ? "" : "s") << ")\n";
}

void runCamera(const Paths& paths, cv::CascadeClassifier& detector, int camera, double threshold) {
  if (!fs::exists(paths.model)) throw std::runtime_error("No trained model. Add at least one person first.");
  auto recognizer = cv::face::LBPHFaceRecognizer::create();
  recognizer->read(paths.model.string());
  recognizer->setThreshold(threshold);
  const auto names = labelNames(readRegistry(paths));
  cv::VideoCapture capture(camera);
  if (!capture.isOpened()) throw std::runtime_error("Cannot open camera " + std::to_string(camera) + ". Check camera permission and device index.");
  std::cout << "Camera active. Press Q or Esc to quit.\n";
  cv::namedWindow("Local Face Match", cv::WINDOW_NORMAL);
  cv::Mat frame;
  while (capture.read(frame)) {
    cv::Mat gray;
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    cv::equalizeHist(gray, gray);
    std::vector<cv::Rect> faces;
    detector.detectMultiScale(gray, faces, 1.1, 5, 0, cv::Size(60, 60));
    for (const auto& face : faces) {
      const cv::Mat sample = normaliseFace(frame, face);
      int label = -1;
      double confidence = 0.0;
      recognizer->predict(sample, label, confidence);
      std::string text = "Unknown";
      cv::Scalar colour(0, 0, 255);
      const auto found = names.find(label);
      if (label >= 0 && found != names.end()) {
        text = found->second + " " + std::to_string(static_cast<int>(confidence));
        colour = cv::Scalar(0, 200, 0);
      }
      cv::rectangle(frame, face, colour, 2);
      cv::putText(frame, text, {face.x, std::max(22, face.y - 8)}, cv::FONT_HERSHEY_SIMPLEX, 0.65, colour, 2);
    }
    cv::imshow("Local Face Match", frame);
    const int key = cv::waitKey(1) & 0xff;
    if (key == 'q' || key == 'Q' || key == 27) break;
  }
  capture.release();
  cv::destroyAllWindows();
}

void usage() {
  std::cout << R"(Local Face Match — private, on-device identification

Usage:
  local-face-match --cascade PATH add "Name" photo1.jpg [photo2.jpg ...]
  local-face-match --cascade PATH remove "Name"
  local-face-match --cascade PATH list
  local-face-match --cascade PATH camera [--camera-index N] [--threshold N]
  local-face-match --cascade PATH retrain

Use only with the informed consent of each enrolled person. Data stays under ./data.
)";
}

} // namespace

int main(int argc, char* argv[]) {
  try {
    if (argc < 2) { usage(); return 1; }
    std::string cascadePath;
    int index = 1;
    while (index < argc && std::string(argv[index]).rfind("--", 0) == 0) {
      const std::string option = argv[index++];
      if (option == "--cascade" && index < argc) cascadePath = argv[index++];
      else { std::cerr << "Unknown or incomplete option: " << option << "\n"; return 1; }
    }
    if (cascadePath.empty() || index >= argc) { usage(); return 1; }
    cv::CascadeClassifier detector;
    if (!detector.load(cascadePath)) throw std::runtime_error("Could not load Haar cascade: " + cascadePath);
    const Paths paths;
    ensureStorage(paths);
    const std::string command = argv[index++];
    if (command == "add") {
      if (index >= argc) throw std::runtime_error("add requires a name and at least one photo.");
      const std::string name = argv[index++];
      std::vector<std::string> sources;
      while (index < argc) sources.emplace_back(argv[index++]);
      addPerson(paths, detector, name, sources);
    } else if (command == "remove") {
      if (index != argc - 1) throw std::runtime_error("remove requires exactly one name.");
      removePerson(paths, argv[index]);
    } else if (command == "list") {
      if (index != argc) throw std::runtime_error("list takes no arguments.");
      listPeople(paths);
    } else if (command == "retrain") {
      if (index != argc) throw std::runtime_error("retrain takes no arguments.");
      trainModel(paths);
    } else if (command == "camera") {
      int camera = 0;
      double threshold = kDefaultThreshold;
      while (index < argc) {
        const std::string option = argv[index++];
        if (option == "--camera-index" && index < argc) camera = std::stoi(argv[index++]);
        else if (option == "--threshold" && index < argc) threshold = std::stod(argv[index++]);
        else throw std::runtime_error("Unknown or incomplete camera option: " + option);
      }
      runCamera(paths, detector, camera, threshold);
    } else {
      usage();
      return 1;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
