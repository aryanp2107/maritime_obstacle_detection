#include "SimpleTracker.hpp"

// how much two boxes overlap (0-1)
float overlap(cv::Rect a, cv::Rect b) {
    int inter = (a & b).area();
    int uni = a.area() + b.area() - inter;
    if (uni <= 0) {
        return 0;
    }
    return (float)inter / uni;
}

std::vector<RawTrack> SimpleTracker::update(std::vector<cv::Rect> detections) {
    // detections used
    std::vector<bool> used(detections.size(), false);

    // match each track to the detection it overlaps with most
    for (int i = 0; i < tracks.size(); i++) {
        int best = -1;
        float bestScore = 0.3;  // minimum amount of overlap needed
        for (int j = 0; j < detections.size(); j++) {
            if (used[j]) {
                continue;
            }
            float score = overlap(tracks[i].box, detections[j]);
            if (score > bestScore) {
                bestScore = score;
                best = j;
            }
        }
        if (best == -1) {
            // no detection matched
            tracks[i].missed++;
        } else {
            // raw detection box(no smoothing)
            used[best] = true;
            tracks[i].box = detections[best];
            tracks[i].missed = 0;
        }
    }

    // new track for every detection with no track
    for (int j = 0; j < detections.size(); j++) {
        if (used[j]) {
            continue;
        }
        Item t;
        t.id = nextId;
        nextId++;
        t.box = detections[j];
        t.missed = 0;
        tracks.push_back(t);
    }

    // remove tracks that were <=30
    std::vector<Item> kept;
    for (int i = 0; i < tracks.size(); i++) {
        if (tracks[i].missed <= 30) {
            kept.push_back(tracks[i]);
        }
    }
    tracks = kept;

    // return list
    std::vector<RawTrack> result;
    for (int i = 0; i < tracks.size(); i++) {
        RawTrack b;
        b.id = tracks[i].id;
        b.box = tracks[i].box;
        result.push_back(b);
    }
    return result;
}
