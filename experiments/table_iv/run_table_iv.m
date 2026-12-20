function run_table_iv()
% Evaluate the external RGPI implementation on each cropped intensity pair.
    set(groot, 'DefaultFigureVisible', 'off');
    assert(strcmpi(which('RGPI'), fullfile(pwd, 'RGPI.p')));
    assert(strcmpi(which('pro'), fullfile(pwd, 'pro.p')));
    data = load('inputs.mat', 'observed', 'estimated');
    scores = zeros(size(data.observed, 3), 1);
    for k = 1:numel(scores)
        scores(k) = RGPI(double(data.observed(:,:,k)), double(data.estimated(:,:,k)), 4, 9);
    end
    assert(isreal(scores) && all(isfinite(scores)));
    save('scores.mat', 'scores', '-v7');
    fprintf('Mean RGPI %+.5f across %d scenes\n', mean(scores), numel(scores));
end
