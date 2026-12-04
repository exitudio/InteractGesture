import numpy as np
from scipy import linalg
joints_list = {'beat_smplx_joints': {'pelvis': [3, 3], 'left_hip': [3, 6], 'right_hip': [3, 9], 'spine1': [3, 12], 'left_knee': [3, 15], 'right_knee': [3, 18], 'spine2': [3, 21], 'left_ankle': [3, 24], 'right_ankle': [3, 27], 'spine3': [3, 30], 'left_foot': [3, 33], 'right_foot': [3, 36], 'neck': [3, 39], 'left_collar': [3, 42], 'right_collar': [3, 45], 'head': [3, 48], 'left_shoulder': [3, 51], 'right_shoulder': [3, 54], 'left_elbow': [3, 57], 'right_elbow': [3, 60], 'left_wrist': [3, 63], 'right_wrist': [3, 66], 'jaw': [3, 69], 'left_eye_smplhf': [3, 72], 'right_eye_smplhf': [3, 75], 'left_index1': [3, 78], 'left_index2': [3, 81], 'left_index3': [3, 84], 'left_middle1': [3, 87], 'left_middle2': [3, 90], 'left_middle3': [3, 93], 'left_pinky1': [3, 96], 'left_pinky2': [3, 99], 'left_pinky3': [3, 102], 'left_ring1': [3, 105], 'left_ring2': [3, 108], 'left_ring3': [3, 111], 'left_thumb1': [3, 114], 'left_thumb2': [3, 117], 'left_thumb3': [3, 120], 'right_index1': [3, 123], 'right_index2': [3, 126], 'right_index3': [3, 129], 'right_middle1': [3, 132], 'right_middle2': [3, 135], 'right_middle3': [3, 138], 'right_pinky1': [3, 141], 'right_pinky2': [3, 144], 'right_pinky3': [3, 147], 'right_ring1': [3, 150], 'right_ring2': [3, 153], 'right_ring3': [3, 156], 'right_thumb1': [3, 159], 'right_thumb2': [3, 162], 'right_thumb3': [3, 165]}, 'beat_smplx_no_eyes': {'pelvis': 3, 'left_hip': 3, 'right_hip': 3, 'spine1': 3, 'left_knee': 3, 'right_knee': 3, 'spine2': 3, 'left_ankle': 3, 'right_ankle': 3, 'spine3': 3, 'left_foot': 3, 'right_foot': 3, 'neck': 3, 'left_collar': 3, 'right_collar': 3, 'head': 3, 'left_shoulder': 3, 'right_shoulder': 3, 'left_elbow': 3, 'right_elbow': 3, 'left_wrist': 3, 'right_wrist': 3, 'jaw': 3, 'left_index1': 3, 'left_index2': 3, 'left_index3': 3, 'left_middle1': 3, 'left_middle2': 3, 'left_middle3': 3, 'left_pinky1': 3, 'left_pinky2': 3, 'left_pinky3': 3, 'left_ring1': 3, 'left_ring2': 3, 'left_ring3': 3, 'left_thumb1': 3, 'left_thumb2': 3, 'left_thumb3': 3, 'right_index1': 3, 'right_index2': 3, 'right_index3': 3, 'right_middle1': 3, 'right_middle2': 3, 'right_middle3': 3, 'right_pinky1': 3, 'right_pinky2': 3, 'right_pinky3': 3, 'right_ring1': 3, 'right_ring2': 3, 'right_ring3': 3, 'right_thumb1': 3, 'right_thumb2': 3, 'right_thumb3': 3}, 'beat_smplx_full': {'pelvis': 3, 'left_hip': 3, 'right_hip': 3, 'spine1': 3, 'left_knee': 3, 'right_knee': 3, 'spine2': 3, 'left_ankle': 3, 'right_ankle': 3, 'spine3': 3, 'left_foot': 3, 'right_foot': 3, 'neck': 3, 'left_collar': 3, 'right_collar': 3, 'head': 3, 'left_shoulder': 3, 'right_shoulder': 3, 'left_elbow': 3, 'right_elbow': 3, 'left_wrist': 3, 'right_wrist': 3, 'jaw': 3, 'left_eye_smplhf': 3, 'right_eye_smplhf': 3, 'left_index1': 3, 'left_index2': 3, 'left_index3': 3, 'left_middle1': 3, 'left_middle2': 3, 'left_middle3': 3, 'left_pinky1': 3, 'left_pinky2': 3, 'left_pinky3': 3, 'left_ring1': 3, 'left_ring2': 3, 'left_ring3': 3, 'left_thumb1': 3, 'left_thumb2': 3, 'left_thumb3': 3, 'right_index1': 3, 'right_index2': 3, 'right_index3': 3, 'right_middle1': 3, 'right_middle2': 3, 'right_middle3': 3, 'right_pinky1': 3, 'right_pinky2': 3, 'right_pinky3': 3, 'right_ring1': 3, 'right_ring2': 3, 'right_ring3': 3, 'right_thumb1': 3, 'right_thumb2': 3, 'right_thumb3': 3}, 'beat_smplx_upall': {'spine1': 3, 'spine2': 3, 'spine3': 3, 'neck': 3, 'left_collar': 3, 'right_collar': 3, 'head': 3, 'left_shoulder': 3, 'right_shoulder': 3, 'left_elbow': 3, 'right_elbow': 3, 'left_wrist': 3, 'right_wrist': 3, 'left_index1': 3, 'left_index2': 3, 'left_index3': 3, 'left_middle1': 3, 'left_middle2': 3, 'left_middle3': 3, 'left_pinky1': 3, 'left_pinky2': 3, 'left_pinky3': 3, 'left_ring1': 3, 'left_ring2': 3, 'left_ring3': 3, 'left_thumb1': 3, 'left_thumb2': 3, 'left_thumb3': 3, 'right_index1': 3, 'right_index2': 3, 'right_index3': 3, 'right_middle1': 3, 'right_middle2': 3, 'right_middle3': 3, 'right_pinky1': 3, 'right_pinky2': 3, 'right_pinky3': 3, 'right_ring1': 3, 'right_ring2': 3, 'right_ring3': 3, 'right_thumb1': 3, 'right_thumb2': 3, 'right_thumb3': 3}, 'beat_smplx_upper': {'spine1': 3, 'spine2': 3, 'spine3': 3, 'neck': 3, 'left_collar': 3, 'right_collar': 3, 'head': 3, 'left_shoulder': 3, 'right_shoulder': 3, 'left_elbow': 3, 'right_elbow': 3, 'left_wrist': 3, 'right_wrist': 3}, 'beat_smplx_hands': {'left_index1': 3, 'left_index2': 3, 'left_index3': 3, 'left_middle1': 3, 'left_middle2': 3, 'left_middle3': 3, 'left_pinky1': 3, 'left_pinky2': 3, 'left_pinky3': 3, 'left_ring1': 3, 'left_ring2': 3, 'left_ring3': 3, 'left_thumb1': 3, 'left_thumb2': 3, 'left_thumb3': 3, 'right_index1': 3, 'right_index2': 3, 'right_index3': 3, 'right_middle1': 3, 'right_middle2': 3, 'right_middle3': 3, 'right_pinky1': 3, 'right_pinky2': 3, 'right_pinky3': 3, 'right_ring1': 3, 'right_ring2': 3, 'right_ring3': 3, 'right_thumb1': 3, 'right_thumb2': 3, 'right_thumb3': 3}, 'beat_smplx_lower': {'pelvis': 3, 'left_hip': 3, 'right_hip': 3, 'left_knee': 3, 'right_knee': 3, 'left_ankle': 3, 'right_ankle': 3, 'left_foot': 3, 'right_foot': 3}, 'beat_smplx_face': {'jaw': 3}}

class FIDCalculator(object):
    '''
    todo
    '''
    def __init__(self):
        self.gt_rot = None # pandas dataframe for n frames * joints * 6
        self.gt_pos = None # n frames * (joints + 13) * 3
        self.op_rot = None # pandas dataframe for n frames * joints * 6
        self.op_pos = None # n frames * (joints + 13) * 3


    def load(self, path, load_type, save_pos=False):
        '''
        select gt or op for load_type
        '''
        parser = BVHParser()
        parsed_data = parser.parse(path)
        if load_type == 'gt':
            self.gt_rot = parsed_data.values
        elif load_type == 'op':
            self.op_rot = parsed_data.values
        else: print('error, select gt or op for load_type')

        if save_pos:
            mp = MocapParameterizer('position')
            positions = mp.fit_transform([parsed_data])
            if load_type == 'gt':
                self.gt_pos = positions[0].values
            elif load_type == 'op':
                self.op_pos = positions[0].values
            else: print('error, select gt or op for load_type')


    def _joint_selector(self, selected_joints, ori_data):
        selected_data = pd.DataFrame(columns=[])

        for joint_name in selected_joints:
            selected_data[joint_name] = ori_data[joint_name]
        return selected_data.to_numpy()


    def cal_vol(self, dtype):
        if dtype == 'pos':
            gt = self.gt_pos
            op = self.op_pos
        else:
            gt = self.gt_rot
            op = self.op_rot

        gt_v = gt.to_numpy()[1:, :] - gt.to_numpy()[0:-1, :]
        op_v = op.to_numpy()[1:, :] - op.to_numpy()[0:-1, :]
        if dtype == 'pos':
            self.gt_vol_pos = pd.DataFrame(gt_v, columns = gt.columns.tolist())
            self.op_vol_pos = pd.DataFrame(op_v, columns = gt.columns.tolist())
        else:
            self.gt_vol_rot = pd.DataFrame(gt_v, columns = gt.columns.tolist())
            self.op_vol_rot = pd.DataFrame(op_v, columns = gt.columns.tolist())


    @staticmethod
    def frechet_distance(samples_A, samples_B):
        A_mu = np.mean(samples_A, axis=0)
        A_sigma = np.cov(samples_A, rowvar=False)
        B_mu = np.mean(samples_B, axis=0)
        B_sigma = np.cov(samples_B, rowvar=False)
        try:
            frechet_dist = FIDCalculator.calculate_frechet_distance(A_mu, A_sigma, B_mu, B_sigma)
        except ValueError:
            frechet_dist = 1e+10
        return frechet_dist


    @staticmethod
    def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
        """ from https://github.com/mseitzer/pytorch-fid/blob/master/fid_score.py """
        """Numpy implementation of the Frechet Distance.
        The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
        and X_2 ~ N(mu_2, C_2) is
                d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2)).
        Stable version by Dougal J. Sutherland.
        Params:
        -- mu1   : Numpy array containing the activations of a layer of the
                    inception net (like returned by the function 'get_predictions')
                    for generated samples.
        -- mu2   : The sample mean over activations, precalculated on an
                    representative data set.
        -- sigma1: The covariance matrix over activations for generated samples.
        -- sigma2: The covariance matrix over activations, precalculated on an
                    representative data set.
        Returns:
        --   : The Frechet Distance.
        """

        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        #print(mu1[0], mu2[0])
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        #print(sigma1[0], sigma2[0])
        assert mu1.shape == mu2.shape, \
            'Training and test mean vectors have different lengths'
        assert sigma1.shape == sigma2.shape, \
            'Training and test covariances have different dimensions'

        diff = mu1 - mu2

        # Product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        #print(diff, covmean[0])
        if not np.isfinite(covmean).all():
            msg = ('fid calculation produces singular product; '
                    'adding %s to diagonal of cov estimates') % eps
            print(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        # Numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError('Imaginary component {}'.format(m))
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        return (diff.dot(diff) + np.trace(sigma1) +
                np.trace(sigma2) - 2 * tr_covmean)


    def calculate_fid(self, cal_type, joint_type, high_level_opt):

        if cal_type == 'pos':
            if self.gt_pos.shape != self.op_pos.shape:
                min_val = min(self.gt_pos.shape[0],self.op_pos.shape[0])
                gt = self.gt_pos[:min_val]
                op = self.op_pos[:min_val]
            else:
                gt = self.gt_pos
                op = self.op_pos
            full_body = gt.columns.tolist()
        elif cal_type == 'rot':
            if self.gt_rot.shape != self.op_rot.shape:
                min_val = min(self.gt_rot.shape[0],self.op_rot.shape[0])
                gt = self.gt_rot[:min_val]
                op = self.op_rot[:min_val]
            else:
                gt = self.gt_rot
                op = self.op_rot
            full_body_with_offset = gt.columns.tolist()
            full_body = [o for o in full_body_with_offset if ('position' not in o)]
        elif cal_type == 'pos_vol':
            assert self.gt_vol_pos.shape == self.op_vol_pos.shape
            gt = self.gt_vol_pos
            op = self.op_vol_pos
            full_body_with_offset = gt.columns.tolist()
            full_body = gt.columns.tolist()
        elif cal_type == 'rot_vol':
            assert self.gt_vol_rot.shape == self.op_vol_rot.shape
            gt = self.gt_vol_rot
            op = self.op_vol_rot
            full_body_with_offset = gt.columns.tolist()
            full_body = [o for o in full_body_with_offset if ('position' not in o)]
        #print(f'full_body contains {len(full_body)//3} joints')

        if joint_type == 'full_upper_body':
            selected_body = [o for o in full_body if ('Leg' not in o) and ('Foot' not in o) and ('Toe' not in o)]
        elif joint_type == 'upper_body':
            selected_body = [o for o in full_body if ('Hand' not in o) and ('Leg' not in o) and ('Foot' not in o) and ('Toe' not in o)]
        elif joint_type == 'fingers':
            selected_body = [o for o in full_body if ('Hand' in o)]
        elif joint_type == 'indivdual':
            pass
        else: print('error, plz select correct joint type')
        #print(f'calculate fid for {len(selected_body)//3} joints')

        gt = self._joint_selector(selected_body, gt)
        op = self._joint_selector(selected_body, op)

        if high_level_opt == 'fid':
            fid = FIDCalculator.frechet_distance(gt, op)
            return fid
        elif high_level_opt == 'var':
            var_gt = gt.var()
            var_op = op.var()
            return var_gt, var_op
        elif high_level_opt == 'mean':
            mean_gt = gt.mean()
            mean_op = op.mean()
            return mean_gt, mean_op
        else: return 0
