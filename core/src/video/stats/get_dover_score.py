    def get_dover_score(self, dover_inputs: list[str], dover_type: str) -> float:
        """
        Get dover score.

        Args:
            dover_input (list[dict]): List of dover input.
            dover_type (str): Dover type.

        Returns:
            float: Dover score.
        """
        all_try_count = 0       # All request times
        exception_count = 0     # Exception times
        max_sleep_time = 15     # Max sleep time

        data = {'videos': dover_inputs}
        max_retry_count = config_loader._get_config_value(self._task_name).get(dover_type).get('max_retry_count')
        return_key = config_loader._get_config_value(self._task_name).get(dover_type).get('return_key')

        while exception_count < max_retry_count:
            api_key = config_loader._get_config_value(self._task_name).get(dover_type).get('api_key')
            request_url = config_loader._get_config_value(self._task_name).get(dover_type).get('request_url')
            # Prepare headers
            headers = {
                'Authorization': api_key,
                'Content-Type': 'application/json'
            }
            try:
                all_try_count += 1
                response = requests.post(request_url, json=data, headers=headers, timeout=120)
                try:
                    if response.status_code == 200:
                        return response.json()[return_key]
                    else:
                        logger.warning(f'API request failed in {dover_type} with status {response.status_code}: {response.text}.')
                except Exception as e:
                    exception_count += 1
                    logger.error(f'Error to get {dover_type}: {traceback.format_exc()}.')
            except Exception as e:
                logger.error(f'Error to get {dover_type}: {e}.')
            time.sleep(min(all_try_count * 3, max_sleep_time))

        logger.error(f'Request failed after {all_try_count} tries for {dover_type}.')
        return

    def process_row(self, row: pa.StructScalar) -> dict:
        """
        Process a single row from the RecordBatch to get multiple tags.

        Args:
            row (pa.StructScalar): Single row from RecordBatch.

        Returns:
            dict: Dictionary containing all tags.
        """
        
        quality_type = config_loader._get_config_value(self._task_name).get('quality_type')
        # Initialize results dictionary
        results = {quality_type: None}

        try:
            read_columns_dict = config_loader._get_config_value(self._task_name).get('read_columns')
            with tempfile.NamedTemporaryFile(suffix='.mp4') as input_temp_path:
                input_temp_path.write(row[read_columns_dict['video_bytes']])
                input_temp_path.flush()
                result = process_single_video(
                    input_temp_path.name,
                    start_index=row[read_columns_dict['start_index']],
                    frame_num_set=row[read_columns_dict['frame_num_set']],
                    fps=row[read_columns_dict['fps']],
                    fps_target=row[read_columns_dict['fps_target']]
                )

                dover_score = self.get_dover_score([result], quality_type)[0]
                if dover_score:
                    results[quality_type] = dover_score
                    self.count += 1

        except Exception as e:
            logger.error(f'Error to get {quality_type}: {traceback.format_exc()}.')
        return results