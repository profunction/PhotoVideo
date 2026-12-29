-- 编译成 /Applications/AI Studio.app。双击启动，从程序坞退出时停止后台服务。
property siteURL : ""

on sh(cmd)
	return do shell script "/bin/bash " & quoted form of ((POSIX path of (path to home folder)) & "AIStudio/app/" & cmd)
end sh

on run
	try
		set siteURL to sh("start.sh")
		open location siteURL
	on error msg
		display dialog msg buttons {"好"} default button 1 with icon stop with title "AI Studio"
		quit
	end try
end run

on reopen
	run
end reopen

on isUp(needle)
	try
		do shell script "curl -s --noproxy '*' -m 3 http://127.0.0.1:17861/api/health | grep -q " & quoted form of needle
		return true
	on error
		return false
	end try
end isUp

on idle
	-- 服务已经自己停了（网页里点了“退出”，或网页关闭后空闲），图标也跟着退出
	if siteURL is not "" and not isUp("aistudio") then
		set siteURL to ""
		quit
	end if
	return 5
end idle

on quit
	if isUp("\"busy\": true") then
		try
			display dialog "还有任务没完成，退出会取消它。确定退出吗？" buttons {"继续运行", "退出"} default button "继续运行" cancel button "继续运行" with title "AI Studio"
		on error number -128
			return
		end try
	end if
	try
		sh("stop.sh")
	end try
	continue quit
end quit
