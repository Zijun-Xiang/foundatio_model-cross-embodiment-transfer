# Round16布局元数据复核

基线3bb2e5d2d5cb9a0e667635cf70881d180000de63。370 mm及[265,75]/[635,75]、中线450已正确记录；29 STL和27实例姿态与Round14完全相同，未重跑主体。

FR16-01 P3：cad/design_parameters.json的robot_layout.base_orientation仍写spacing provisional，和用户370 mm来源冲突；下一次文案更新即可，勿因此重建CAD。

任务区先继续标provisional，不单凭370 mm间距缩成所谓真实公共可达域，不为通过FOV去缩区域。FR14-01在此基线未修；Round17另行复查，不能用Round16生成器pass代替关闭。
