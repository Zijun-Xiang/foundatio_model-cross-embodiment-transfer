            self._load_calibration()

        self.configure()
        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        for i, name in enumerate(JOINT_NAMES):
            self.calibration[name] = MotorCalibration(
                id=i + 1,
                drive_mode=0,
                homing_offset=2048,
                range_min=POSITION_MIN,
                range_max=POSITION_MAX,
            )
        self._save_calibration()
        logger.info(f"Calibration saved to {self.calibration_fpath}")

    def configure(self) -> None:
        self.bus.set_torque(False)

    @check_if_not_connected
    def get_action(self) -> dict[str, float]:
        leader_pos = self.bus.read_positions()
        follower_pos = map_leader_to_follower(leader_pos)
        return {f"{name}.pos": float(follower_pos[i]) for i, name in enumerate(JOINT_NAMES)}

    @check_if_not_connected
    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        self.bus.disconnect()
        logger.info(f"{self} disconnected.")
