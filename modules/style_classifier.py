import numpy as np
import pickle

class StyleClassifier:
    def __init__(self, num_bins=100, num_features_to_select=10, ratio_threshold=2.0):
        """
        Naive Bayes classifier with Mutual Information feature selection.
        Args:
            ratio_threshold (float): The probability ratio required to count a vote.
                                     Paper suggests 2.0.
        """
        self.num_bins = num_bins
        self.num_features_to_select = num_features_to_select
        self.ratio_threshold = ratio_threshold
        
        # Calculate the log threshold once
        self.log_ratio_threshold = np.log(ratio_threshold) if ratio_threshold > 1 else 0
        
        self.distributions = {} 
        self.pairwise_features = {}
        
        self.max_val = 12.0
        self.bin_edges = np.linspace(0, self.max_val, num_bins + 1)
        self.classes_ = []

    def _get_feature_histograms(self, features):
        """ Computes histograms (PMF) for all features. """
        abs_features = np.abs(features)
        abs_features = np.clip(abs_features, 0, self.max_val - 0.0001)
        
        num_features = features.shape[1]
        histograms = np.zeros((num_features, self.num_bins))
        
        for i in range(num_features):
            hist, _ = np.histogram(abs_features[:, i], bins=self.bin_edges, density=False)
            total_count = hist.sum()
            if total_count > 0:
                hist = hist / total_count
            else:
                hist = np.ones(self.num_bins) / self.num_bins 
            histograms[i] = hist
        return histograms

    def _compute_mutual_information(self, hist_a, hist_b):
        p_f = 0.5 * hist_a + 0.5 * hist_b
        epsilon = 1e-10
        p_f = np.maximum(p_f, epsilon)
        hist_a = np.maximum(hist_a, epsilon)
        hist_b = np.maximum(hist_b, epsilon)

        mi_a = np.sum(0.5 * hist_a * np.log2((0.5 * hist_a) / (p_f * 0.5)))
        mi_b = np.sum(0.5 * hist_b * np.log2((0.5 * hist_b) / (p_f * 0.5)))
        return mi_a + mi_b

    def fit(self, dataset):
        print(f"Training Naive Bayes with Ratio Threshold = {self.ratio_threshold}...")
        self.classes_ = list(dataset.keys())
        self.distributions = {}
        
        # 1. Build Distributions
        for class_name, video_list in dataset.items():
            if len(video_list) == 0: continue
            all_features = np.concatenate([v['features'] for v in video_list])
            self.distributions[class_name] = self._get_feature_histograms(all_features)
            
        # 2. Feature Selection
        self.pairwise_features = {}
        if not self.classes_: return
        num_total_features = list(self.distributions.values())[0].shape[0]

        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                c1 = self.classes_[i]
                c2 = self.classes_[j]
                
                mi_scores = []
                for f_idx in range(num_total_features):
                    mi = self._compute_mutual_information(
                        self.distributions[c1][f_idx],
                        self.distributions[c2][f_idx]
                    )
                    mi_scores.append((mi, f_idx))
                
                mi_scores.sort(key=lambda x: x[0], reverse=True)
                top_k_indices = [idx for (score, idx) in mi_scores[:self.num_features_to_select]]
                
                self.pairwise_features[(c1, c2)] = top_k_indices
                self.pairwise_features[(c2, c1)] = top_k_indices
                print(f"  Features for {c1} vs {c2}: {top_k_indices}")

    def _compute_votes_matrix(self, features):
        features_abs = np.abs(features)
        features_abs = np.clip(features_abs, 0, self.max_val - 0.0001)
        
        bin_indices = np.searchsorted(self.bin_edges, features_abs, side='right') - 1
        bin_indices = np.clip(bin_indices, 0, self.num_bins - 1)
        
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        votes_matrix = np.zeros((features.shape[0], len(self.classes_)), dtype=np.int32)
        epsilon = 1e-10
        
        for i in range(len(self.classes_)):
            for j in range(i + 1, len(self.classes_)):
                c1 = self.classes_[i]
                c2 = self.classes_[j]
                
                feat_indices = self.pairwise_features[(c1, c2)]
                relevant_bins = bin_indices[:, feat_indices]
                feat_grid = np.array(feat_indices).reshape(1, -1)
                
                probs_c1 = self.distributions[c1][feat_grid, relevant_bins]
                probs_c2 = self.distributions[c2][feat_grid, relevant_bins]
                
                log_prob_c1 = np.sum(np.log(np.maximum(probs_c1, epsilon)), axis=1)
                log_prob_c2 = np.sum(np.log(np.maximum(probs_c2, epsilon)), axis=1)
                
                c1_idx = class_to_idx[c1]
                c2_idx = class_to_idx[c2]
                
                diff = log_prob_c1 - log_prob_c2
                
                mask_c1 = diff > self.log_ratio_threshold
                votes_matrix[mask_c1, c1_idx] += 1
                
                mask_c2 = diff < -self.log_ratio_threshold
                votes_matrix[mask_c2, c2_idx] += 1
                
        return votes_matrix, class_to_idx

    def predict_video(self, features):
        votes_matrix, class_to_idx = self._compute_votes_matrix(features)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        
        total_video_votes = np.sum(votes_matrix, axis=0)
        
        if np.sum(total_video_votes) == 0:
            return "Unclassified", total_video_votes
            
        winner_idx = np.argmax(total_video_votes)
        winner_class = idx_to_class[winner_idx]
        
        vote_dict = {c: total_video_votes[class_to_idx[c]] for c in self.classes_}
        return winner_class, vote_dict

    def predict_blocks(self, features):
        votes_matrix, class_to_idx = self._compute_votes_matrix(features)
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        
        has_votes = np.sum(votes_matrix, axis=1) > 0
        winner_indices = np.argmax(votes_matrix, axis=1)
        
        block_labels = []
        for i in range(len(winner_indices)):
            if has_votes[i]:
                block_labels.append(idx_to_class[winner_indices[i]])
            else:
                block_labels.append("Unclassified")
        
        return np.array(block_labels) # Return as numpy array for compatibility

    def evaluate_model(self, test_dataset):
        """
        Runs evaluation on test dataset and prints report.
        Similar to the 'train_and_evaluate' function in classifiers_imp1.
        """
        print(f"\n--- Detailed Evaluation: NAIVE BAYES ---")
        header = f"{'Video Name':<25} | {'True':<8} | {'Pred':<8} | {'Vid?':<4} | {'Votes (Top)':<12}"
        print(header)
        print("-" * len(header))

        correct_videos = 0
        total_videos = 0

        for true_label, video_list in test_dataset.items():
            for vid_data in video_list:
                total_videos += 1
                features = vid_data['features']
                
                pred_label, vote_dict = self.predict_video(features)
                
                is_correct = (pred_label == true_label)
                if is_correct:
                    correct_videos += 1
                
                vid_mark = "V" if is_correct else "X"
                short_name = vid_data['video_name'][:23] + ".." if len(vid_data['video_name']) > 25 else vid_data['video_name']
                
                # Get votes for the winner class safely
                if isinstance(vote_dict, dict) and pred_label in vote_dict:
                    winner_votes = vote_dict[pred_label]
                else:
                    winner_votes = 0

                print(f"{short_name:<25} | {true_label:<8} | {pred_label:<8} | {vid_mark:<4} | {winner_votes:<12}")

        accuracy = (correct_videos / total_videos) * 100 if total_videos > 0 else 0
        print("-" * len(header))
        print(f"=== SUMMARY (NAIVE BAYES) ===")
        print(f"Video Accuracy: {accuracy:.1f}% ({correct_videos}/{total_videos})")
        
        return accuracy

    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)