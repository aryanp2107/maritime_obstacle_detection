#include "KalmanTracker.hpp"

// how much two boxes overlap (0-1)
float iou(cv::Rect a, cv::Rect b) {
    int inter = (a & b).area();
    int uni = a.area() + b.area() - inter;
    if (uni <= 0) {
        return 0;
    }
    return (float)inter / uni;
}

cv::KalmanFilter MultiTracker::makeFilter(cv::Rect box) {
    // 8 state numbers (position and speed) + 4 numbers measured
    cv::KalmanFilter kf(8, 4, 0);

    // the object moves at the same speed in each frame
    kf.transitionMatrix = (cv::Mat_<float>(8, 8) <<
        1,0,0,0,1,0,0,0,
        0,1,0,0,0,1,0,0,
        0,0,1,0,0,0,1,0,
        0,0,0,1,0,0,0,1,
        0,0,0,0,1,0,0,0,
        0,0,0,0,0,1,0,0,
        0,0,0,0,0,0,1,0,
        0,0,0,0,0,0,0,1);

    // measure x, y, width, height
    cv::setIdentity(kf.measurementMatrix);

    // trust of motion and the measurement
    cv::setIdentity(kf.processNoiseCov, cv::Scalar(0.01));
    cv::setIdentity(kf.measurementNoiseCov, cv::Scalar(0.1));
    cv::setIdentity(kf.errorCovPost, cv::Scalar(1));

    // start state in middle of the first box
    kf.statePost.at<float>(0) = box.x + box.width / 2;
    kf.statePost.at<float>(1) = box.y + box.height / 2;
    kf.statePost.at<float>(2) = box.width;
    kf.statePost.at<float>(3) = box.height;
    return kf;
}

std::vector<TrackedBox> MultiTracker::update(std::vector<cv::Rect> detections) {
    // 1. each track guesses where object moved to
    for (int i = 0; i < tracks.size(); i++) {
        cv::Mat p = tracks[i].kf.predict();
        float cx = p.at<float>(0);
        float cy = p.at<float>(1);
        float w = p.at<float>(2);
        float h = p.at<float>(3);
        tracks[i].box = cv::Rect(cx - w / 2, cy - h / 2, w, h);
    }

    // remember detections used
    std::vector<bool> used(detections.size(), false);

    // 2. match each track to the detection it overlaps with most
    for (int i = 0; i < tracks.size(); i++) {
        int best = -1;
        float bestScore = 0.3;  // minimum amount of overlap needed
        for (int j = 0; j < detections.size(); j++) {
            if (used[j]) {
                continue;
            }
            float score = iou(tracks[i].box, detections[j]);
            if (score > bestScore) {
                bestScore = score;
                best = j;
            }
        }
        if (best == -1) {
            // no detection matched
            tracks[i].missed++;
        } else {
            // correct filter using the matched box
            used[best] = true;
            cv::Rect d = detections[best];
            cv::Mat m = (cv::Mat_<float>(4, 1) <<d.x+d.width/2, d.y+d.height/2, d.width, d.height);
            cv::Mat c = tracks[i].kf.correct(m);
            float cx = c.at<float>(0);
            float cy = c.at<float>(1);
            float w = c.at<float>(2);
            float h = c.at<float>(3);
            tracks[i].box = cv::Rect(cx-w / 2, cy-h /2, w, h);
            tracks[i].missed = 0;
        }
    }

    // 3. new track for every detection with no track
    for (int j = 0; j < detections.size(); j++) {
        if (used[j]) {
            continue;
        }

        Track t;
        t.id = nextId;
        nextId++;
        t.kf = makeFilter(detections[j]);
        t.box = detections[j];
        t.missed = 0;
        tracks.push_back(t);
    }

    // 4. remove tracks that were <=30
    std::vector<Track> kept;
    for (int i = 0; i < tracks.size(); i++) {
        if (tracks[i].missed <= 30) {
            kept.push_back(tracks[i]);
        }
    }
    tracks = kept;

    // return list
    std::vector<TrackedBox> result;
    for (int i = 0; i < tracks.size(); i++) {
        TrackedBox b;
        b.id = tracks[i].id;
        b.box = tracks[i].box;
        result.push_back(b);
    }
    return result;
}
